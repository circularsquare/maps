# Docs review, share track-2

Share: `docs/track-and-service.md` (T&S) from line 1684, "6.3 Trains, lines, schedules", to the end (line 3614). Line
numbers are those of commit 07735d6f3. Code paths are under `sim/src/track/` unless they start with `app/`.

## Summary

- **Size**: 1,931 lines, 198.6 KB of the file's 383.0 KB, about 495 task ids.
- **How much could go**: about 64 KB of 198.6 (32%) without losing a rule, leaving about 135 KB. 17.8 KB of that is
  passages measured one by one (table under "Shouldn't be there"). The rest is my estimate per section (cut plan) for
  task ids and dates, repeats of track-rules.md and tightening. No trial rewrite was made. Roughly 6 KB of the 64
  moves to another doc.
- **Finds**: wrong now 11; contradicts itself or another doc 4; said twice 6; shouldn't be there 9 kinds; hard to use 6;
  design 3.
- **The numbers are good.** About 142 named constants match the code. What went stale is routing prose, function names
  and lists of cases.
- **Split**: yes, into seven files with T&S kept as an index (last section). Cut first, then split.

## Wrong now, in order of harm

1. **Loops: a preference that was removed.** "Reversals and loops", L1988-1993: "when the quickest way turns back on the
   way more often ... the way round is taken however long ... (`Network::carry_worth`, T-4223)". The function went with the
   old stop router (commit 8dd2314d8, T-5687). `net/cycle.rs` `route_lap` compares seconds only, tie to the circle, and a
   stored `LoopKind::Circle` forces a circle. The next sentence (L1993-1995) says so. An agent chasing a wrong balloon
   would look for this rule or write it again. Also L1986 "nothing else stores it", against L1993 "Closing an open line
   stores `LoopKind::Circle`". Fix: delete from "The route search's closing hop" to "T-4223)", and "nothing else stores it".
2. **The return run is no longer routed apart.** "Platform picks", L1840-1842 (`partner_return`, "the partner lookup only
   where...") and L1825 "The kept return goes, so it is routed to the pick". The function is gone. One router finds and stores both
   runs (R21; `net/cycle.rs` `route_cycle`, `apply_runs`). An agent would fix a wrong return platform in a second pass that does not
   exist. Fix: delete both, point to R21.
3. **Which edits can't be undone: the list is short.** "Removing constructed track refunds nothing", L2685-2687, names four.
   `EditMode::charged()` also ends undo for redrawing a constructed bus or ferry route (`wasm/bus.rs` 89, `wasm/ferry.rs` 91),
   station upgrades (`wasm/upgrades.rs`), passages (`wasm/links.rs` 171), joins on built track that change the price
   (`wasm/joins.rs` 95), and edits in `crossovers.rs` 1644, `onetrack.rs`, `platpic.rs` 206 and `move_plan.rs` 422. An agent adding
   a paid edit would leave it undoable, against the rule at the end of the same paragraph. Fix: "Any edit that charges for something built is
   final (`EditMode::charged`)", no list.
4. **How far a turnback crossover may sit.** "Reversing partway", L1982: "within 200 m of the platform (`wasm/crossovers.rs`,
   T-4860)". The limit is `THROAT_MAX_M` 450 (`throat.rs` 82), which L469 and R80 have right. An agent would "fix" the code to
   200 or write a test for it. Fix: delete the bracket, point to R80.
5. **Fare curve node count.** "Fares", L2857: "A save keeps its nodes as set, 1 to 12". L2796 says 1 to 50, and the code
   follows 50 (`app/src/game/fareCurve.ts` `MAX_NODES`, `tidyNodes`). 12 is `MAX_ZONES`, for zone prices. An agent would cap
   saved curves at 12 and lose the player's nodes. The comment on `MAX_NODES` ("saves keep the list as it is") is off too:
   `tidyNodes` cuts to 50. Fix: delete the sentence, correct the comment.
6. **Buses do accelerate.** "Run", L3355 "No accelerating drawn". Buses speed up and brake at 1.1 m/s² inside the hop's time
   (`bus.rs` `BUS_ACCEL`, `ramp`; T-3908). L3445 "the run has no acceleration" is about the time a stop costs, and reads as the
   same claim. An agent would treat a bus's moving speed as a bug. Fix: "Buses speed up and brake at 1.1 m/s² within the
   hop's time, which the stop cost already covers".
7. **"Two train kinds."** "Trains and lines", L1688, and "Trains", L2688-2691 (car and high-speed car only). Tram cars are a third kind
   with their own fleet, price (US$2M) and top speed, set by the line's stops, and monorail cars are in the
   code too (`wasm/money.rs` `FLEET_ROWS`, nine fleets). An agent adding a fleet or a price would miss trams. Fix: one table in
   the money section: vehicle, price, running cost, fleet slot. L1688 points to it and to "Tram track".
   Monorail is not buildable by players yet, so its row can wait for its own docs stage.
8. **Level ranges.** L2478, L2486, L2730-2731, L2737: viaduct "+1 to +5", bored "-2 to -5", stations "-1 to -5". Levels now run -30 to
   +30 in fifths (T-4711, T-4754; `MIN_LEVEL`, `MAX_LEVEL`), and the prices carry on past 5 (`at_level`). L2733 "pays the dearest
   structure" is right on whole levels; a fraction of a level is blended (`upkeep_km_along`), which it doesn't say. An agent would clamp or refuse
   level 7. Fix: "+1 and up", "-2 and down", and one line on fractions.
9. **Dead names.** L2007 `Arrived::Terminus` (now R100 and `TurnCosts`), L2619 `apply_priced` (now `commit_edit` with
   `EditMode`), L2637 `double_ok`. L2276 says eras are saved as `ERA2`; the app reads up to `ERA4`
   (`app/src/workers/demandCache.ts` 113).
10. **Points on a fresh load.** "Regions, points and stars" says the score is the past 24 hours before the first solve. On
    screen it is a dash until the first full result (`app/src/game/points.ts` `pointsShown`).
11. **A broken sentence.** "Bus stations", L3408-3409: "its own Construct row (kind 17); the / it is sold no upgrade". Some words were
    lost. Fix: drop "the".

**Missing, worth a line each**
- A port can't be removed while a ferry line stops there (`net/stations.rs` `StationInUse`; `wasm/ferry_tests.rs` 163).
  6.9 says only that removing a line leaves its ports, and R35 says removing a station always succeeds.
- A fare area can be switched off (`FareArea.off`, T-3778). "Fare zones", L2904, doesn't say so.

## Contradicts itself or another doc

The code follows the second of each pair.

1. L1988-1993 "taken however long" / L1994 "by real seconds alone" (find 1).
2. L1982 "within 200 m" / L469 "up to 450 m along its own tracks" (find 4).
3. L2857 "1 to 12" / L2796 "1 to `MAX_NODES` 50" (find 5).
4. R35 "Removing a stop, platform or station always succeeds" / the port refusal in code. Row wording is Anita's: either
   say "train station" there or let a port go with its stops.

Outside the share: `boarding.rs` line 1 cites "6.3" for boarding, which is 6.6.

## Said in more than one place

1. **track-rules.md rows restated as prose** in "Trains and lines" and "Reversals and loops": R21, R22, R24, R25, R27, R28, R44, R62, R67, R73, R77,
   R100, R106, D1, D3, D4, E9, E20, E26. The row stays (track-rules.md says it is the authority). Keep in T&S only what a row
   can't hold: what is stored and the names of the functions. This is the largest cut, about 12 KB.
2. **The fare for a pair at the mean of its two stops' multiples**: L2839-2844 and again L2862-2868. Keep the second.
3. **Transfer fare**: L2799, L2868, L2903, L2921-2923, L2936-2941. Keep L2936.
4. **Station upgrade prices**: L2574-2578 and "Station upgrades" in 6.1. Keep one table, in money.
5. **Waiting caps** (5,000, 200, 667): 6.6 L3123-3125 and 6.7 L3365. Keep 6.6.
6. **Weekend rules** are given inside Scheduling, Departures, Moved trains, Exact daily and the 90 s gap. One "Weekends"
   section can hold them.

## Shouldn't be there

| What | Lines | Bytes | Where it goes |
|---|---|---|---|
| Making single track double and double single: no control sends a track count since T-7067 | 2621-2655 | 4,226 | delete but for 3 lines (design find 1) |
| Old-save fare conversions | 2808-2814, 2826-2828, 2848-2860 | 2,276 | delete; `fareCurve.ts` and `income.ts` do it |
| Save blocks and what a save without them does | 2127-2135, 2168-2171, 2216-2219, 2275-2276, 2285-2286, 3473-3482, 3605-3614 | 4,191 | delete, see below |
| How the terrain classes were made | 2501-2515 | 1,538 | the header of `pipeline/world_terrain.py` |
| What the panels show | 2701-2708, 2726-2727, 2752-2755, 2446-2448 | 1,587 | ui-panels.md, ui-inspectors.md where not already there |
| Boarding figures in panels, measurements | 3219-3232 | 1,371 | ui-inspectors.md; keep how "left behind" is counted |
| How a busway is drawn | 3448-3452 | 559 | ui-map.md |
| Ferry route search timings | 3540-3544 | 451 | notes |
| Fare rule said twice, upgrade prices said twice | 2862-2871 or 2839-2844, 2575-2578 | 1,623 | merge |
| **Total measured** | | **17,822** | |

- **Save blocks**: about 41 block names in this share, each with a level and "a save without it...". Few are in the format
  section of architecture.md (11). Nobody changing a timetable needs them, and someone changing the format reads
  `save/encode.rs` and `save/decode.rs`. Before deleting, check that each block has a comment there saying what it holds. One rule stays,
  once, in architecture.md: a missing block means the default.
- **Reasons**: quotes from Anita at L2616-2655, L3344-3347, L3385, L3443. Check DECISIONS.md has each before cutting.

## Hard to use

1. **Scheduling is one block of 320 lines** (34 KB) whose first bullet runs L2080-2183. The 90 s gap, exact daily trains and
   weekends are only findable by search. `checks/doc_lint.py` flags it, with Trains and lines (216), 6.7 (243), Fares (197), Blueprint
   (177) and 6.6 (159), as over 150 lines.
2. **Fares is one bullet of about 190 lines** (L2759-2952): settling, the curve, countries, cities, zones, transfers, the base's split.
3. **Rebuilding constructed track** (L2595-2670) is a track-building rule under "running costs".
4. **Departures** (L2220-2305): 85 lines, with the indentation broken at L2264-2271 so the bullet ends early.
5. **Other docs cite bold names as if they were headings** ("Waypoints", "Platform stops", "Rebuilding constructed track",
   "Fares by country", "Exact stops"). They can't be linked. The split should make them headings.
6. **docs/code-map.md never names T&S**, so an agent who starts from the code map doesn't get here. The codes R, D and E are used without
   saying they are rows of track-rules.md.

## The design itself

1. **Remove the single/double rebuild path** (`Want.tracks`, `wider_ok`, `single_refusal`, `passing_cuts` in `wasm/rebuild.rs`). No player
   can reach it since T-7067; only tests and `edit_bench` do. Worth a task: check what Add a track still shares, then
   delete the rest with 35 lines of doc.
2. **Too many passes move departures**: spare time share, phase, pacing at merges, timed pairs, player moves, auto-space, then the 90 s gap,
   each with a weekend copy. The doc itself admits the later ones can undo the earlier (L2376). Worth a design task: could one
   placing step take all the limits at once, with weekends as a second input and no second set of rules?
3. **Loops have several kinds of exception** (circle, balloon, every pass, an end moved to a branch). Not worth a task alone. Look at it
   if loop code is next opened for another reason.

## Cut plan

Each row is one sitting for one agent. Sizes in KB. "After" is an estimate.

| # | Edit | Before | After |
|---|---|---|---|
| 1 | Fix the 11 wrong statements and add the 2 missing lines, in place. Do this first; it needs nothing else | - | - |
| 2 | Trains and lines (25.5 -> 15.0), Line groups (2.9 -> 1.8), Reversals and loops (14.3 -> 7.5): drop what rows hold; headings for Speed limits, Stops, Exact stops, Platform picks, Waypoints, Loops | 42.7 | 24.3 |
| 3 | Scheduling (34.1 -> 22.0), Trains on a running line (4.5 -> 4.0): headings for Hours, Counts, Headway mode, Weekends, Departures, Spacing, Nudges and moves, Exact daily trains, The 90 s gap, Auto-space | 38.6 | 26.0 |
| 4 | Construction prices (11.3 -> 8.5), Blueprint and running costs (18.7 -> 11.0): Rebuilding moves to track building; prices, running costs and upkeep become tables | 30.0 | 19.5 |
| 5 | Fares (19.7 -> 13.0), Regions and points (4.8 -> 4.3), Loan (2.7, unchanged): headings for Settling, Curve, Countries and cities, Zones, Transfers, Split between lines | 27.2 | 20.0 |
| 6 | Edits (4.9 -> 3.5), Boarding (15.4 -> 12.0) | 20.3 | 15.5 |
| 7 | Bus lines (28.2 -> 20.0), Ferry routes (5.7 -> 4.8), Ferry lines (5.9 -> 4.8): headings for Route, Stops, Speed, Money and BRT, Bus stations, Busways, Loops | 39.8 | 29.6 |
| | **Total** | **198.6** | **134.9** |

Edits 2 and 3 need someone who reads the code as they go. 4 to 7 are mostly moving and deleting.

## Splitting the file

**Yes, after the cuts.** With both shares cut it is still about 240 KB, and nobody needs more than a third of it.

| New file | Holds | Who needs it |
|---|---|---|
| `track-building.md` | 6.1, Rebuilding constructed track, track joins from 6.2 | track, stations, levels |
| `capacity.md` | rest of 6.2 | delay, headway limits |
| `lines.md` | 6.3 Trains and lines, Line groups, Reversals and loops | routing, stops |
| `timetables.md` | 6.3 Scheduling, Trains on a running line | departures, weekends |
| `money.md` | 6.4 | prices, fares, points, loan |
| `boarding.md` | 6.6 | train loads, platform crowds |
| `buses-and-ferries.md` | 6.7 to 6.9 | buses, BRT, busways, ferries |
| `track-and-service.md` | an index of about 40 lines: each old section number and bold name, and its file | anyone following an old link |

6.5 Edits goes to architecture.md, since it is about what the worker sends and recalculates.

**What would break**
- **Citations**: about 100 lines outside notes name the file (SPEC.md 6, ui-building.md about 35, the wiki about 20, code comments about 20, research 5), many by
  section number. Notes hold another 1,783 lines in 826 files. The index keeps all of them usable, as interface.md and demand.md
  did after their splits. Change the docs, SPEC.md and wiki lines in the same edit; leave notes alone.
- **Wiki**: `tools/wiki_build.py` checks that each "Exact rule:" line names a real doc and heading, so those lines change with the
  split and `wiki/read/` is rebuilt. `checks/agent-tree.mjs` reads the same lines.
- **doc_lint**: with `--base` (in gates) it flags a section over 150 lines in a new file, so sections must be cut or given headings
  before they move. It only reads `docs/*.md`, so no subfolder.
- **track-rules.md** line 4 names section 6.1, and `checks/track-rules.mjs` accepts only real headings for new tests.
- **code-map.md**: nothing breaks. Add the seven files to it, which fixes "Hard to use" 6.
- `tools/opensource/export.py` takes the whole docs folder, so it needs nothing.

Order: edit 1, then edits 2 to 7 with track-1's, then one sitting that only moves text, writes the index and fixes links.

## Checked in code

- 822 backticked names against the code: the missing ones are in finds 1, 2 and 9.
- About 142 constants, all matching: vehicle, track and station prices, upkeep, running costs, fares, bus, BRT, busway, ferry and boarding
  numbers, spacing (24 phases, 9 shares), 80 settle rounds, pacing 3%, 0.2% and 0.5%, move range, exact daily limits, ledger folding, loan, start cash.
- Behaviour read in code: loops, turn costs, how stops are removed, undo and charging, bus speeds, ferry boats and fleets, fare
  curve and zones, points, terrain retries, waiting caps.

## Not checked

- On trust: how pacing, spacing, timed pairs, the 90 s gap and auto-space behave beyond their constants and names; the base fare's split between
  lines; bus stop placing and crossings; exact daily count changes; ferry route search.
- Whether every save block has a comment in `save/`, and whether DECISIONS.md holds each quoted reason.
- Whether each panel detail marked for ui docs is already there.
- No tests run, no game opened.
