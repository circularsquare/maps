# T-8573: Real railways get the number of tracks the map shows

From master's code; the rule was tried in a scratch copy on all 63 saved plans. Nothing was built, no save made. Scripts and trial: `artifacts/trainworld/scratch/t8573p/` (`trial.patch`; the form below is its switch `VAR=R FILL=1.0`).
**Small**: about 15 lines of Python in one file, three tests. After 0.6, for the next rebuild. The 63 shipped networks stay as they are.
**What a player gets:** in a rebuilt Saint Petersburg the line out of Ladozhsky has its 3 double tracks again. Melbourne, Osaka, Madrid, Lisbon and Fukuoka lose double tracks that exist only on our side. No city's plan holds fewer suburban trains than today, and seven hold more. PATH is T-8641.
**Goal, suggested:** "A main line's double tracks don't depend on which of the map's two tracks each line was drawn on, and its trains run as well as in the shipped networks."

## Where the count comes from (`realcorridors.build`, the loop that sets `cap` and `fresh`)
1. `cap` starts from the map: half the parallel tracks within 30 m, rounded up.
2. `apart` raises it to the number of line groups that share no mapped track. The map draws a double track as two tracks, so lines on the up track and lines on the down track count as two railways. **This is the fault.**
3. If a double track is still over `APART_LOAD` (1.15 of what it can carry), `cap` goes to the number of routes, and `pack` fills each to `PACK_LOAD_RAIL` (0.6).
- **Ladozhsky:** the map has one double track for 29 km. Shipped: all lines on one of its two tracks, far too full, so step 3 gives 3 double tracks at under 0.6. New plan: the shapes moved a few metres, the lines split over both tracks, step 2 gives 2 at 0.8 and step 3 never runs.
- **Second fault:** a piece partly in tunnel counts only tracks with its first stretch's tunnel tag, so some count 0 (Osaka 87 km, New York 36, Moscow 25). Compare each sample with the tunnel tag of the mapped track nearest it instead.

## The rule
1. **Main-line trains of one company share whatever tracks are there.** Where every line on a piece is main line and of one operator, `apart` is not used.
2. **A main line gets more track once a double track is over 1.0 full,** not 1.15 (`APART_LOAD_RAIL`, beside `PACK_LOAD_RAIL`). It is still filled to 0.6.

Anything else stays as it is: metros, trams, two named companies, a metro and a main line on one piece.

**Where the data names no operator, all main lines count as one company.** That is every city made from OSM, and London's National Rail. The test works only in Tokyo, Paris, New York, Toronto, Sendai and for London's Overground. It earns its one condition in Tokyo: without it Keisei's main line and JR's Narita branch share one double track for 7.5 km and go 3 km round.
- **What its absence costs:** nothing found. Lines of two OSM names lose a double track on 36 km: Melbourne 20 (Metro and V/Line), Osaka 12, Fukuoka 3, Lisbon 1. On all of it the map shows no more tracks than the rule gives.
- **Filling it from OSM** would be easy (the tags are in the extract) but wrong: JR West and JR Kyushu are each spelled two ways, Berlin has DB Regio three ways, and companies share track. A name doesn't say whose track it is.

## The limits: add past 1.0, fill to 0.6
Evidence: suburban lines in saves already built (`real63/out`, `real63old/out`; `fill.mjs` on 15 saves, `fill2.mjs` on 20 for the last three rows). "Full" is the planner's own load for the trains asked, on the double track each line was really laid on.

| Busiest double track | Lines | Run under 90% of the trains asked | Held for over a fifth of the trip |
|---|---|---|---|
| 0.45-0.6 | 122 | 1% | 1% |
| 0.6-0.75 | 56 | 0% | 9% |
| 0.75-0.9 | 55 | 9% | 31% |
| 0.95-1.0 | 21 | 19% | 43% |
| 1.0-1.05 | 29 | 45% | 31% |
| 1.05-1.1 | 23 | 61% | 26% |

With 1.15 kept, Lisbon's plan holds 50 trains an hour, not 55 (one line down 18%), and 21 lines in Osaka fall by more than 5%. Adding from 0.9 gives far more invented track (Osaka 161 km).

## All 63 plans (`real63/out`, main line only)
Extra track is km of double track over the map's count. Trains are suburban trains an hour the plan can hold, by its own estimate. The last two columns are km that lose a double track, and km whose fullest one goes past 0.6 / past 0.9.

| | Extra, now > rule | Trains, now > rule | Lose | Past 0.6 / 0.9 |
|---|---|---|---|---|
| Osaka | 118 > 96 | 764 > 781 | 42 | 41 / 18 |
| Melbourne | 33 > 8 | 180 > 197 | 31 | 29 / 9 |
| Fukuoka; Madrid; Lisbon | 14, 11, 9 > 0, 0, 1 | 174, 68, 55, the same | 14, 10, 9 | 14, 10, 8 / 0 |
| Barcelona; Paris; Moscow | 38, 7, 218 > 29, 2, 255 | 128, 189 the same; 274 > 294 | 7, 7, 6 | 7, 5, 6 / 0, 0, 2 |
| Brussels; Guangzhou; Rio | 7, 5, 3 > 2, 0, 0 | 82 > 83; 25, 65 the same | 5, 5, 3 | 5, 5, 3 / 1, 0, 0 |
| Seoul; Stockholm; London | 1, 4, 4 > 0, 0, 3 | 38, 65, 323, the same | 1, 1, 1 | 1, 1, 1 / 0 |
| Only gain: Saint Petersburg; Tokyo; Sapporo | 209, 74, 70 > 241, 71, 71 | 261, 1,208, 37 > 269, 1,220, 42 | 0 | 0 / 0 |

- Chicago, New York, Rome and Taiwan gain 2-9 km of double track; trains the same. The other 42 cities don't change. In Osaka 26 km, and up to 7 km in four other cities, was cut up differently and is not in the last two columns.
- **Lines that fall by more than 5% in the plan:** Osaka 9 (worst 9%), Melbourne 4 (9%), Moscow 4 (7%). Nowhere else.
- Ladozhsky: 3 double tracks for 29.4 of 29.7 km. Vitebsky keeps 6, Paveletsky 2 to 6: too many trains asked, which is T-8638.

**Not taken: joining up and down tracks inside `apart` for every kind of line.** Same main-line counts, but London's Bakerloo and Northern share one double track and the Tube holds 220 trains an hour, not 233; trams lose 17 an hour each in Moscow and Saint Petersburg.

## Checks
- **Tests** in `test_realcorridors.py`, in the way of `TrackFamilyTests`: six suburban lines over two joined parallel tracks get the same double tracks whether they lie on one or are split over both; two operators side by side keep one each; a main line at 1.05 gets a second. Read the operator with `.get`: the test's lines have none.
- **Plans, no build:** `all.py` (63 cities, 2 cores, about 20 minutes; empty `plans/` first), then `diff63.py`: the table above.
- **Proof before any rebuild, with T-8572 in** (without it lines pile onto one double track whatever the plan says). Suburban trains an hour that run:

| Build with `realsave` | Shipped | Last rebuild | Must reach |
|---|---|---|---|
| Saint Petersburg: all, Ladozhsky, Vitebsky | 250, 56, 86 | 227, 34, 85 | 238, 51, 77 |
| Moscow: all, Paveletsky | 252, 66 | 217, 31 | 239, 59 |
| Osaka (loses the most) | 767 | 779 | 730 |
| Melbourne (loses the most outside Japan) | 150 | 135 | 143 |
| London | 312 | 313 | 297 |

- **What stops a city:** a suburban line running 20% fewer trains than shipped and under 90% of what it asks, or the city's suburban trains down 5%. Between shipped and the last rebuild no line of 271 in Berlin, London, Madrid, Nagoya and Fukuoka fell that far, so it isn't noise. `realcompare.py` already names lines past 20%; `noise.mjs` counts them, `runs.mjs` gives the sums. The later full rebuild is read the same way.

## Order
T-8573 and T-8572 in either order (no shared code), then the proof, then T-8574, then one rebuild.

## Production files
- `trainworld/pipeline/realcorridors.py`
- `trainworld/pipeline/test_realcorridors.py`
- `trainworld/docs/architecture.md`

## After the second check (orchestrator, 01-01; goes before the text above)
The check says "simplest". Its small points, all taken:
- Read the operator with `.get`, as said above; the trial's patch indexes it and would fail on the existing test.
- `pack_load` and the new rule look at the same lines: either both take high-speed lines in or neither does. Say which and why.
- A unit test for the tunnel tag fix.
- What stops a city: a line counts only when it loses more than 2 trains an hour as well (3 to 2 is a third, and nothing a player sees), and it is compared with the last rebuild as well as with what players have now, since Melbourne and Moscow had dropped before this change. Lines are matched by name and stops; a line that can't be matched is listed, never skipped without a word.
- The list of the proof also names the waits at shared track (trips held over 20%), and the four cities beside Osaka with re-cut pieces.

