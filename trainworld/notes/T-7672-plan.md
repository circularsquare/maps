# T-7672 plan: a run's pieces share one place where they meet

Written 2026-12-24 against master 6f8f5dbcc. Diagnosis: notes/T-7672.md. Nothing here was built or run; what the pictures will look like is worked out from
the code and the diagnosis pictures. One landing.

**Two things to know first**
1. *"The same place to the bit for all 28,711 joints" can't be promised.* It holds for every joint on a save with no refused joint (the typical save: the whole table).
   On the big save the joints near the 8 sharp corners may move, because the pieces there are drawn somewhere else. What can be promised, and is tested, is under
   "What stays the same".
2. *The gap goes, but a line that is on different sides of its neighbours before and after the corner then crosses them.* Today the white gap hides that change of side.

## Model

**Invariant: where a run goes from one drawn piece to the next, the two ends are in one meeting point, so they store one place.**

- The sim's rows already say it: rows of one line with the same run and branch, in order of entry. No angle or distance is asked.
- Why nothing simpler: leaving the angle out of today's guess is fewer lines, but it still asks the ground a question the route has answered, and it would tie ends no train runs between.
- Track rules: 0 rows added, 0 removed. R37 and R39 already say it ("a line's touching strokes slide into one band").

## Settled questions

**Can `JOINT_COS` and `find_joints` go for runs?** For sharing a place, yes: within a run neither decides any more. They stay for two other jobs:
- Which piece a chain runs on into (`mate` in `Tracks::from_polylines`). A chain has a heading, and bundles follow it. Letting it run on round a 60-80 degree corner, or back on
  itself where a run turns back, would change bundles. So `mate`, `chains` numbering and `ties` keep today's candidates.
- Ends no single run joins: the forward run's end and the return run's start, and branches (turn legs, terminal platforms, other platforms) off a run. Their rows aren't consecutive.

So `meets` = today's joints plus the route's. `find_joints` itself is unchanged.

**The kink.** Both ends take the place of the chain that comes first in `chain_order` (the longer, steadier one). The other chain slides to it: `meet` in `table.rs` spreads the shift
with a flat start and end, over about 100 m of track for the three worst (estimate from `spread_px`), less if another held joint is nearer. So there is a slope, not a step. The single tracks are
also pulled the 2 m onto the double's middle over 25 m, as at any other double (`ease_onto_doubles`). The corner in the rails stays, and shows once bundles are open.

**The three worst places**, zoomed in to about 16.4:

| Line | Today | After |
|---|---|---|
| 240 Line 10 | the light green line stops at the station's edge and goes on to the left of the dark green ones | one line; it crosses the dark green ones on a slant beside the station's edge |
| 2 Line 3 | the green line steps sideways by over half its width | one line that slides across; any crossing is with a line of the same green, so it looks like a bulge |
| 24 Mashtul El-Suq | orange stops above the purple pair, a white gap, goes on below it | one line; it crosses the purple pair on a slant |

From about zoom 16.7 in, each line is on its own track and nothing changes. The builder can't choose which side of the corner the slant is on: it is on the chain that comes later.

**The other lines' order there.** Not changed on purpose. The bundles before and after the corner are ordered apart, because no chain of the refused line runs through. Their order, and so the
crossing, stays. One steady order through such a corner is a separate task (title below). A neighbour that already meets at that point isn't re-tied: only ends of the same line share a point.

**Stopped and unrouted lines.** `line_polylines_by` sends rows for every line with a route, running or not, and for planned track; run and entry come from the route, not from trains. Those are covered.
A broken line, or one with no path, sends no rows, so nothing changes. Buses and ferries aren't in this table.

**What stays the same**
- Today's joints are all still joints. A point can only gain ends, never lose one.
- With no added joint in a save, the table is the same to the bit: nothing else reads the new columns.
- With one, it can differ on the chains through that joint, and on lines in a bundle with them there: the pulled tracks are a little longer, which can move those chains in `chain_order`.
  The size of that isn't known. Step 6 prints it and has a stop rule.
- Tried on paper and dropped: sharing the place only after the bundles are settled. Then every bundle is the same to the bit, but the singles aren't pulled onto the double, and a step of 2 m (2.6 px at zoom 16.4) is left.
  That keeps goal Lines 2 untrue.

## Changes

1. `PolylineLayout` (`near.rs`) gets the run, entry and branch columns; `LINE_LAYOUT` (`bundles.rs`) fills them (1, 2, 13).
2. `Tracks` gets, by packed row, the stroke that draws it (its own, or the one `drawn_by` names; none for a row too short to draw). `from_polylines` fills it after the strokes are sorted.
   `write_views` (`table.rs`) reads it, and its own `stroke_of` and `drawing` go.
3. New `route_joints` (`near.rs`): the routed rows (not stroke rows) in order of line, run, branch, entry. Each two neighbours whose entry rises give a pair of stroke ends.
   - Rows with no stroke are passed over, so the rows either side of one still meet.
   - Points are in travel order, so the pair is the first row's last point and the next row's first.
   - A row drawn by itself: that end of its stroke, `turned` taken into account. A row another stroke draws: the stroke's end nearest that point, and only within the stroke's half width plus
     `JOINT_SLACK_M`; else no joint, as the row ends partway along the stroke (0 cases in the three saves).
   - Two rows of one stroke give nothing where the end is the same one.
   - It must not find the end by nearness for a row drawn by itself: on Asahikawa's line 35 both rows cover the same track, so both their ends lie on each other.
4. `meeting_points` takes pairs of ends from both `find_joints` and `route_joints`. `cand`, `mate` and `ties` are still made from `find_joints` alone.
5. `scramble_polylines` in the tests turns single rows round, which breaks travel order for a real run. It must turn whole runs (points reversed and entries counted backwards) and single rows only
   where entries don't rise (`pack_rows` gives every row entry 0, so those tests stay as they are). No expected result changes. If one does, stop and report.
6. Tests, in `places_tests.rs`, each under the heading "High-speed track and lines sharing track":
   - New: a double meeting two singles that leave at 65 degrees, singles in a bundle and the double not. Every end at the joint is within the map check's limit at every zoom. Copy
     `places_drawn_gap_none_where_a_double_meets_its_singles` and give its rows runs and entries. It must fail with the route columns blanked.
   - New: a run that turns back on one single track, both rows over the same window. The two ends store the same row, and the far ends aren't tied to them.
   - New, ignored, on `T6179_SAVE`: lay out the save's rows, and again with run, entry and branch blanked, which is master's rule in the same run. Print the points that gained ends, and every other
     joint whose stored row differs, with its line and its distance to the nearest gained point.
     - Typical save: the two tables are equal, byte for byte.
     - Big save: 23 pairs gained, on the lines in notes/T-7672.md.
     - **Stop rule:** a differing joint on a line that neither passes a gained point nor shares a bundle with a line that does. Report it, don't tune.
7. `docs/ui-map.md`, the sentence with `JOINT_SLACK_M`: a run's pieces meet wherever the run goes from one to the next; other ends by the distance and angle rule.

The check that found this (`drawnJoins.ts`, `clockInvariants.ts`) is not touched.

## Readers

| What | Where (`trainworld/sim/src/track/`) | After |
|---|---|---|
| `Tracks.meets`, owner `near.rs` | near.rs:319, 325, 333 (`ease_onto_doubles`); table.rs:146 (`Stops::of`), 511, 555 (`view_places`); wasm/places_tests.rs:1558 (`meetings`) | same shape, more ends a point |
| `Stop.joint` | table.rs:196, 202, 203, 224, 225, 559, 560, 632 | unchanged |
| `Tracks.ties` | places/bundle.rs:905; wasm/places_tests.rs:96, 199, 1533 | unchanged |
| `JOINT_COS` | places/mod.rs:32; near.rs:249 | unchanged |
| `JOINT_SLACK_M` | places/mod.rs:31; near.rs:235, 245 | also `route_joints` |
| `col_drawn_by` | near.rs:430; table.rs:780; wasm/bundles.rs:16 | table.rs's goes |
| `stroke_of` | table.rs:753, 755, 777, 782 | goes, read from `Tracks` |

`meet` works through the ends chain by chain and already handles a point that several chains share, and one chain that comes by twice (its loop test), which is what a turn back is if both its rows are in one chain.

"Rows in a row" is now said in three places: `consecutive_rows` (wasm/polylines.rs, on the sim's rows), `consecutiveRows` (railPolylines.ts, the check) and `route_joints` (on packed rows).
They read three different forms of the row. The check's should stay its own, or it would agree with a mistake here.

## Deletes

- `trainworld/sim/src/track/places/table.rs`: `stroke_of` and the `drawing` map in `write_views`.
- Nothing else. The angle rule isn't an old model kept beside a new one: it answers other questions (above).

## What the player will see

Lines no longer break at the edge of wide stations when zoomed to about 13 to 16.5. At some of those stations the line now visibly crosses the lines next to it. Zoomed in further, nothing changes. Next to
those stations lines may sit a pixel or a few differently. No new text, control or refusal.

## Not asked for

- Follow-up task, not in this build: **A line keeps its side of its neighbours through a sharp corner.** At the edge of 8 wide stations on the big save a line changes sides with its neighbours. After this
  fix that shows as a crossing. Goal Lines 3 wants one steady order. Worth looking at the pictures first.

## Goals

- **Lines 2**, "A line's drawn path has no gaps at joins, on any save": what this is for. True within a run after it, as far as stored places go. Between runs and branches it still rests on the distance and angle rule; the check doesn't look there.
- **Lines 3**, "in one steady order": already untrue at these corners, no further away. The change of side becomes easier to see.
- **Lines 1**, one width: the ends share their width too; at a corner a line may now narrow gradually where it jumped.
- **Track 8**: 0 rows. No other goal is touched, and no refusal or rollback is added.

## Edit time

No work in the edit itself. The layout already runs over all lines after an edit, in its own worker. This adds one sort and one pass over the rows (43,204 on the big save), no search on the ground, no scan in a loop. The gained joints add
points only on the chains that slide. No timing was made. `edit-work.mjs` doesn't measure that worker, so no count is asked for.

## Derived state

None kept between edits. The row-to-stroke list is made and dropped with `Tracks`. Between an edit and the next layout `keepPlaces` (railPolylines.ts) copies old places by position; both ends now have the same one to copy.

## Production files

- `trainworld/sim/src/track/places/near.rs#PolylineLayout#Tracks#route_joints#meeting_points#from_polylines` (`route_joints` is new)
- `trainworld/sim/src/track/places/table.rs#write_views`
- `trainworld/sim/src/track/wasm/bundles.rs#LINE_LAYOUT`
- `trainworld/sim/src/track/wasm/places_tests.rs#scramble_polylines#places_route_joins_a_double_and_singles_at_a_sharp_corner#places_route_joins_a_run_that_turns_back#places_real_save_route_joints_against_the_angle_rule` (the last three are new)
- `trainworld/docs/ui-map.md`

## Done

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` passes. The worker list allows it.
- The ignored test, once on each player's save, its printout in the report:
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test places_real_save_route_joints_against_the_angle_rule --save <save> --ignored --nocapture`,
  `<save>` being `artifacts/trainworld/scratch/t7672/player-typical.save`, then `player-big.save` there. Write the path like that: the worker list allows it, and refuses the whole path from C:.
  `--save` takes only files in the tree or its scratch folder, so the orchestrator copies both there from `artifacts/trainworld/perfbench/saves/` at launch.
- Built WASM and typecheck, then one game run on the big save once its sweep is through: no "I5 drawn gap" banner (master: 23, on 13 lines-at-a-joint), and pictures of lines 240, 2 and 24 at zoom 16.4 beside
  `artifacts/trainworld/review/t7672-line240-z16.4.png`, `t7672-line2-z16.4.png` and `t7672-line24-z16.4.png`. Asahikawa takes about 10 minutes to open, so only the turn-back test covers it.
- Changelog: one raw item, lines no longer break at the edge of wide stations.
- If a new test doesn't reproduce the fault with the route columns blanked in 2 runs, stop and report the shape needed.

Estimate: 60-75 minutes, builder Gemini Neon. The nearest finished task is T-7453, the join rule before this one (56 lines added, 29 removed); landings.jsonl holds no minutes, so the time is a judgement.

VERDICT: simplest
