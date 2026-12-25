# T-7818 plan: a longer platform grows toward the side with room

**Call made mid-build, 12-25 14:30 (orchestrator, to t7818):** Your test stops at its first bad row, so each run shows one setup fault. Before another run: write in notes/T-7818.md which row failed each of the last three times, expected and got, and whether it was the scene or the code. Then let the rows collect their failures (each row returns its message, one assert at the end lists them all), read rows 7 and later once against how the game lays such track (a branch or an island drawn the player's way, docs/test-scenes.md), and run once. At most two more runs of this test. If a row still fails because its scene won't build, drop that row and name it in the report; if it fails because the new platform is wrong, stop and report 'Code written' with the numbers. Rows 1 to 6 passing carry the task.

**Call made mid-build, 12-25 14:36 (orchestrator, to t7818):** Good notes: row 7 found a real fault and it is fixed, the rest was scenes. The rerun limit now refuses the test, which is right: don't look for another way to run it. Move the scene as you described (row 8b's crossover at 1610..1690; if that needs anything more, drop row 8b and name it), run agent_cargo.py check, and report 'Code written' with Fate: left: this test, then the full run. I resume you for exactly that, and the resume may run it again.

**Call made mid-build, 12-25 14:40 (orchestrator, to t7818):** Run the t7818 test once now. If row 8b's scene still doesn't build, drop that row; if another row fails, stop and report the numbers. When it passes: the full Rust run (agent_cargo.py test --full), WASM, edit-work.mjs --saves typical, then --saves big, held-saves, gates. List each changed expectation in the older tests (edit_table_tests branch_off_a_station, answer_tests t7227) old and new with why. Report Fate: done if all hold.

**Call made mid-build, 12-25 14:50 (orchestrator, to t7818):** Reviewed: artifacts/trainworld/review/t7818-T-7818-code-written-20261225144600153696-opus.md; the examples and fixes are in it. t7227's changed scene is accepted. (1) As the review says: one rule for every slide, carry the lines, then anchor, whether or not it leaves the piece; the check on stations in between goes, check_anchor refuses real overlaps. Test: its four-track example, S grows past B on other tracks, with a running line and with a planned line using a blueprint crossover there. (2) The rounding pad stays in the hard limit; only the 3 m and the spread distance give way. Test: the 100.0007 m island example. (3) Settled so: a planned branch on a built piece counts as something to move away from in platform_shift, exactly like a real one, but adds NO new refusal in check_anchor: where neither side has room clear of it, the edit does what master does. Test: its example, 100 to 260 m with a planned branch at 1100 and open track west, then the branch constructs. (4) The broken sentence in docs/ui-building.md 860. Put these rows in your one test, collected as the others; at most three runs of it, notes before each rerun. Then check, and report 'Code written' for a short second review; no full run yet.

**Call made mid-build, 12-25 14:54 (orchestrator, to t7818):** Scope is closed (Anita, 12-25, wants this task focused and doesn't care about rounding for its own sake). The four review fixes you have are the last things in. Keep the one-line rounding fix; if its test row costs more than one try, drop the row. Add nothing else: anything new you notice that master also does goes in the report as a line for its own task. T-7819 has the crossover part.

**Call made mid-build, 12-25 15:03 (orchestrator, to t7818):** Second review: artifacts/trainworld/review/t7818-T-7818-code-written-20261225145838261547-opus.md. Three faults, all inside fixes 1 and 3. Settled so: (1) lines are carried ONLY when the middle passes a joint or another cut on the piece; a slide that passes neither leaves every line's path untouched, as master does. Where lines are carried, trim_terminus works wherever the old path ended or turned back at the station, not only at a run's first and last stop. (3) Compare (chainage, node), not chainage alone. (2) One rule: work out the shift with planned branches as real junctions (same hard distance, same nearest obstacle test); if nothing fits, work it out once more without them. Rows: a line that turns back partway at a loose-end station, one step longer and shorter, path unchanged; the same with a joint passed; 850 / 1100 / 260 m accepted as on master. Put the rows added since the first review (11a to 13 and these) in a second test, t7818_a_longer_platform_past_other_track, since they cover other code than the first: at most three runs of it. The first test runs again once its 90 minute limit is over (about 16:05); don't force it. Then check, and report 'Code written'.

**Call made mid-build, 12-25 15:10 (orchestrator, to t7818):** All three stops were scenes, one per run, because a setup that fails still ends the whole test. Wrap each row in std::panic::catch_unwind (AssertUnwindSafe) and push its message to the list, so the next run shows every bad scene and every wrong answer at once. Before it, read the setups of rows 11a to 16 against the game's rules: a platform can't be placed on a crossover (row 11b's planned one must lie clear of S and of what S grows to on S's own tracks). You get two more runs. After them, a row whose scene still won't build is dropped and named, except the line that turns back partway and the 850 / 1100 / 260 m row, which must pass; a wrong answer from the code is reported with its numbers.

**Call made mid-build, 12-25 15:20 (orchestrator, to t7818):** Third review: artifacts/trainworld/review/t7818-T-7818-code-written-20261225151646227978-opus.md. Fixes 2 and 3 are right; one patch left, as it says: read from the OLD path, before carrying, whether the line reversed at the station's old cut (its arrival followed directly by the opposite departure), and trim only those turns; walked no longer guesses a turn in the middle of a run. Add its row (A - S - T - B, S over the joint, T kept, path the same but for the renamed parts). Row 14: a single platform south of the track, so no strip meets the branch; it must be accepted with shift 0. I ran the first test at 15:17: it stops in row 8b's setup with NeedCrossovers (reach_tests.rs:1542): drop row 8b, and wrap its rows in catch_unwind too. Then run both tests, at most two runs each. The first test's limit is over about 16:05, or I run it for you if you report. When both pass, no further review: rebase onto master, the full Rust run, WASM, edit-work typical then big, held-saves --landing, changelog item, gates, and report Fate: done.

**Call made mid-build, 12-25 15:28 (orchestrator, to t7818):** I ran both tests with --force at 15:24. t7818_a_longer_platform_past_other_track: PASS, all rows, 14 and 17 included. t7818_a_longer_platform_takes_the_side_with_room: two rows fail (full text: artifacts/trainworld/scratch/orchestrator/t7818_a_longer_platform_takes_the_side_with_room.log). (a) 'island by branch': quote refused, shift Some((1, 160.0, 7.06)), NoRoomToSpread; the curve does not close before the junction. You reported this row passing on run 4, so find by reading which later change (the pad, the hard and wanted limits, branches as junctions) made the shift fall short of least_curve + SPREAD_CLEAR_M, or whether the scene truly has no room on either side; write expected and got in the notes. (b) 'bp slide over turn': its setup stops with NeedCrossovers, a scene. Give it one correction from a scene in docs/test-scenes.md; if that fails, drop it and say in the report which code is then untested. Fix by reading, run check, and report 'Code written' with (a)'s cause; I run the test for you. Don't rebase or start the full run before it passes.

**Call made mid-build, 12-25 15:39 (orchestrator, to t7818):** I ran both tests at 15:45. t7818_a_longer_platform_past_other_track: PASS. The other has two rows left, both settled: (1) 'island by branch': the quote is accepted now; what fails is your own assertion that the S closes before the junction. Your diff doesn't change how a spread's curve is laid (spread.rs only gains least_curve), and master lays the full S on past a joint where every way on allows it (T-4940). So the assertion expects a curve master doesn't choose: remove it, keep the accepted quote and check_row, and put that reason in notes/T-7818.md and as one changed line in the plan's test list. Before you do, read seam_choice once and confirm it takes this road for a station placed at that spot on master too; if it doesn't, stop and report. (2) '9 bp slide over turn': the scene failed its one correction (NothingToConstruct), so drop the row and name in the report what is then only covered by rows 14 and 17. No other change to the code or the rows. Then go on without another single run of the test: rebase onto master, agent_cargo.py test --full (it includes both tests), WASM, edit-work.mjs --saves typical then big, held-saves, changelog item, gates, and the one play.mjs screenshot from the plan. Any failure in the full run: report expected and got before changing an expectation.

**Call made mid-build, 12-25 15:53 (orchestrator, answering t7818's question 1):** Approved: the refusal is outdated there, since the platform now has open track to the east, the same case as t7227 part 3. Add the built station east of mid_b so there is no room on either side, and keep both refusal assertions as they are. Before you add it, keep the accepted case as one assertion too: set_station_props returns 0 and the built crossover is still there and untouched. List both in the report as changed scenes. Then rerun only what the rules ask for after a test-only change, and go on with WASM, edit-work, held-saves, changelog, screenshot and gates. Question: "Full Rust run: 1427 passed, 1 failed: reach_tests::t7329_blueprint_lengthen_leaves_built_crossover_until_construct at line 867. Expected: assert_ne!(b.set_station_props(mid_b, 340, ...), 0) and Junction with auto_off. Got: 0 (accepted), because t7329_scene_at(360, 440, 520) has the built crossover west at 440 and open track east to 1800, so E31 shifts mid_b east clear of the crossover (exact same case as t7227 part 3). Proposal: add a built station east of mid_b (nearer than the crossover at 440, e.g. at 615 len 80 so west edge 575, dist 55 < 79) in that sub-block setup, keeping both assertion"

**Call made mid-build, 12-25 16:21 (orchestrator, to t7818):** Only your report was refused: 6,096 characters, the limit is 6,000. Nothing else is asked. Run nothing again that already passed; put the detail in notes/T-7818.md and report in at most 25 short lines: the full run's result, edit-work on typical and big (each step that got more, in percent), held saves (every line whose route or stops changed), changed expectations and scenes old to new, strings, the changelog item, the screenshot's full path, and anything that failed or wasn't run.

Anita, 12-25: "i think we should improve station length expansion. i think it currently only attempts to extend like equally in both directions? but often
theres a barrier on one end and no barrier on the other. so we could try extending in either direction as well?"

Written 2026-12-25 against master 5d923edfb, by reading only: nothing was built, run or tested. Paths in the prose are under `trainworld/sim/src/track/`.
Two landings. This plan is landing 1. Landing 2 (crossovers) is sketched below and needs its own task id.

## What I found first
- **She is right.** `end_shift` moves the middle only where a loose track end is within 4 m of the platform. Everywhere else both ends grow by the same amount.
- **Today's middle can move safely already.** `end_kept_op` carries the platforms, faces and lines across joints, for lengthening and shortening
  (`t6315_end_station_keeps_its_end_when_lengthened_or_shortened`, `t6728_...`).
- **Four points in notes/T-7818.md I would not build on:**
  1. "A blueprint node on the same piece breaks the line's path": those nodes are crossovers. One touching the platform's tracks is an obstacle or is taken
     out, so the middle never passes it.
  2. "One extra trial for a spread refusal": not needed. The curve the station has today says how much room it needs (section 1).
  3. "A shift can move a station out of its building": a longer platform keeps all of its old ground, so it can't.
  4. Its cost claim misses this: when the middle crosses a joint under a line, the edit holds an `Op::CarryLine`, and `has_other_cost_op` then prices the
     **whole network twice** for that station. T-7675 measured that as 101 s against 9 to 11 s on the big save's longest line. Section 2 fixes it.

## 1. Model and invariant
**A longer platform takes the place nearest to today's that fits, and always covers all of today's platform.**

- With `h` = half the added length, the middle moves by at most `h` either way. That one bound is what keeps every train, rider and building on platform.
- One read-only walk from today's middle gives the distance to the first obstacle on each side. The shift is the smallest that clears both, within `h`. No trial, no search.
- **What each obstacle needs:** what `check_anchor` asks today (1 m, or 0 m against another station inside a piece). Two obstacles get more where there is
  room for it, and the 1 m wins where there isn't:
  - a loose track end: 3 m (`END_PAD`), as a new end station gets. With the bound `h` this gives E31's place exactly for lengthening, so E31's code goes.
  - a junction the station's track curve closes before: the shortest curve that push may have plus `SPREAD_CLEAR_M` (20 m), as `spread_group` asks. Only where today's
    stored push has its curve starting at the platform's end on that side. One new function, `least_curve` in `net/spread.rs`, gives the shortest curve to both.
- **A shorter platform** shrinks equally at both ends. One within 4 m of a loose end keeps that end, as today: otherwise a terminus would come off its end.
- **Nothing fits:** the platform is tried as far from the nearer obstacle as `h` allows, so the refusal names the one on the other side. That is what E31 does now.
- **Why nothing simpler works:** trying "all to one side, then all to the other" costs up to three trials a station and moves platforms further than needed.

**Track rules: 0 rows added, 0 removed, E31 rewritten in place.** Wording: Anita, 12-25: "wordings of track rules fine" (`--rules-ok a-2026-12-25-6`). 28 words:
> A longer platform takes the place nearest to today's that fits and keeps covering all of today's; a shorter one at a loose track end keeps that end.

**Goals:** no new refusal, so Track 4 and 9 are unchanged. Track 1 and 6: only the lengthened station moves, by the player's own click. Nothing differs from what she asked.

## 2. What changes
**Step 1: obstacles have one owner** (`net/stations.rs`).
- New `span_obstacles`: for a stretch of a piece and the platform's tracks, every ramp, flat crossing, other station and blueprint crossover, with where each starts
  and ends. `check_anchor` reports those that hit the platform; its own checks move here. No answer changes. (`geom.rs` `on_ramp` stays for its other callers.)
- New `platform_shift`: walks once each way as far as the longer platform could reach, takes the nearest of the walk's stops and `span_obstacles`, returns the
  shift. It is told whether crossovers may be removed. If they may, a side whose first obstacle is a crossover counts as open.

**Step 2: lengthening uses it** (`wasm/stations.rs`).
- `end_shift` is deleted; callers ask `platform_shift`. `end_kept_op` becomes `slide_op` and serves any shift.
- `clear_crossovers` and `reached_crossovers`: the same loop, asking for the shift again each round, since removing a crossover can uncover a harder obstacle. At
  Construct the length doesn't change, so the shift is 0, as now.
- `lengthen_op`, automatic crossovers off: crossovers are obstacles like any other. The refusal stays for when nothing fits.
- `slide_op`: `trim_terminus` runs when the middle moves into the line's own run, not whenever the platform is longer. When it moves away from the line
  the line is routed again, as shortening an end station does today.
- `slide_op` and `end_slide` (T-7802's) both turn "this many metres along these tracks" into a piece and a place on it. Make that one helper once T-7802 is on master.
- `resize_op`, passing loops: a loose end first, then `extend_loop_op` as today, then the shift where it has nothing to extend.
- Unchanged: stations at a joint from old saves (they can't slide).

- `wasm/edits.rs` `run_move_nodes`: a blueprint station that slides onto a built piece must have that piece's lines checked for a turn it now stands in. The edit already
  says where the station lands: the piece in the `Op::Station` it holds for that node. Add that piece to `touched`, beside today's. This is the piece placing a new
  station checks (`station_ops_with`). A plain move names the piece it is on, so nothing changes there. Built stations need nothing: only unbuilt ones make a turn wait.

**Step 3: the price stays local** (`world/history.rs`): `has_other_cost_op` lets `Op::CarryLine` through. It renames track under a line and costs nothing.

## 3. Readers
| Thing | Read at (master) | Owner after |
|---|---|---|
| `end_shift` | wasm/stations.rs:1465, :1603 | deleted; `platform_shift` |
| `end_kept_op` | wasm/stations.rs:1604 | `slide_op`, called by `resize_op` |
| `loose_end_reached` | wasm/stations.rs:1097, :1425; wasm/tests/reach_tests.rs:82 | placing only |
| `reached_crossovers` | wasm/stations.rs:1499, :1567 | `clear_crossovers`, `lengthen_op` |
| `clear_crossovers` | wasm/stations.rs:1562; wasm/links.rs:342 (Construct) | unchanged for callers |
| `lengthen_op` | wasm/stations.rs:1224 (`set_station_props`), :1886 (`platform_cost`) | one path for price and edit (R36) |
| `trim_terminus` | wasm/stations.rs:1405 | `slide_op` |
| `extend_loop_op` | wasm/stations.rs:1608 | `resize_op` |
| `bp_crossover_hits_span` | net/stations.rs:1118 (stations at a joint), :1187 | `span_obstacles`; the first stays |
| `crossing_hits_span` | net/stations.rs:1112, :1183; net/validate.rs:198, :205 | `span_obstacles`; the others stay |
| `on_ramp` on a platform | net/stations.rs:1107, :1178 | `span_obstacles`; the first stays |
| `has_other_cost_op` | world/history.rs:290, :1899 | `trial_light` |
| `run_move_nodes` | wasm/edits.rs:678, :813 (moves); wasm/stations.rs:1231 (length) | unchanged for callers |
| `min_radius_s_len` in a spread | net/spread.rs:1239 | `least_curve`, read by `spread_group` and `platform_shift` |
| `platform_cost` | app/src/workers/clockQueries.ts:58 (Expand all) | unchanged |
| `set_station_props` | app/src/workers/clockEdits.ts:333, :335 | unchanged |

## Deletes
- `end_shift`, and `end_kept_op` as the loose-end special case.
- The ramp, crossing, overlap and blueprint crossover checks written out inside `check_anchor`.
- Nothing is saved differently, so no save is converted.

## What the player will see
Click + on a station with a junction, a station, a ramp or a crossing near one end. Today it is refused. Now the platform gets longer, mostly or wholly at the
other end. With room at both ends nothing changes. Expand all names only stations that have no room on either side together. Two stations about 310 m apart that couldn't
both reach 320 m (T-7675) now can, where there is room beyond them. The station's dot and name move with its middle: at most 10 m a click, up to 60 m for 120 to 240 m.

- **Before the click:** no change. The + has no hover; Expand all keeps its price and its list.
- **At the click:** the box is drawn longer at both ends until the worker answers (`app/src/map/stationAhead.ts`), then settles to one side. For a click on + that is
  at most 10 m off at each end. End stations already do this. The page doesn't know the obstacles, so a better guess would be a second copy of the rule. Left alone.
- **Texts:** none new, none changed. The refusals stay: track end, another station, junction, tram meeting train track, ramp, crossing, no room to spread, too tight, water, money.

## Not asked for
- No hover on + (Anita, 12-25: "no hover not really necessary").

## Edit time and derived state
- One more walk per station, next to a trial that does several. The list of flat crossings is read once more per piece covered, as `check_anchor` does. No whole-world scan in a loop.
- **Still one trial a station.** Big save, longest line (166 stations, all to 400 m): 9 to 11 s on master (T-7675, about 60 ms a station). This adds only the walk to that, and
  step 3 keeps joints from bringing back whole pricing. The typical save's longest line was never measured; at the same rate 30 stations take about 2 s.
- **Derived state: none.** The shift lives for one call.

## Landing 2, T-7819: a crossover stays where it is when the other side has room (after this one)
- Order in track-rules.md: existing things staying put (2) come before the cheapest automatic choice (3). So growing toward the free side goes first, moving a crossover second.
  It also saves the player the price of a new one.
- `lengthen_op` first asks `platform_shift` with crossovers as obstacles, built ones under a blueprint station too. If that fits, no crossover is touched. If not, landing 1's path.
- E32 rewritten in place, 23 words, the same yes:
  > With automatic crossovers on, a longer platform that fits nowhere else removes the crossovers it reaches and re-lays the lines that used them.
- **Why apart:** these tests lengthen over a crossover with the other side free, and must be made to need the crossover's place again. Between the landings crossovers
  behave as today. The x figures are worked out from the scenes by reading; check each by the crossover still being taken out. "Obstacle" is a built station.

| Test | What it needs |
|---|---|
| `tram_tests.rs` `t7319_lengthen_over_waited_crossover`, Mid | No obstacle: lengthen to at least 260 m. The built crossover at 620 then leaves too little room east |
| the same, First | No obstacle: lengthen to 300 m. If the waited crossover starts past x = 302, start the track nearer First |
| `tram_tests.rs` `t7339_moved_crossover_keeps_the_line_off_a_drawn_bypass` | Obstacle east of Mid, near edge between x = 692 and 780 |
| `tram_tests.rs` `t7339_lengthened_station_keeps_the_line_off_a_drawn_bypass` | Obstacle east of Past, near edge between x = 1101 and 1120 |
| `tram_tests.rs` `t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one` | Start the track at about x = 195, not 0: its end is the obstacle |
| `tram_tests.rs` `t7339_two_blueprint_stations_beside_a_built_crossover` | Obstacle east of Other, near edge between x = 1081 and 1100. It would pass without one, but test nothing |
| `reach_tests.rs`: the `t7329_...` tests with a crossover on one side only | Same as `t7339_moved_...` where they use `t7329_scene_at(360, 440, 520)`; else an obstacle on the free side |
| `edit_table_tests.rs` `over_a_crossover` | Obstacle north of the station |

- No expected result changes. E32's new case (crossover on one side, other side free: it stays, nothing is charged for it) is one more row in the `t7818_...` test.
- 60 to 75 min, Neon.

## Left out
- **Passing loops on single track** still grow both ways, laying more double track at each end, and are refused where one side has no room. Moving one means laying uneven track.
- **Two level platforms of one station on separate pieces** are lengthened one at a time, so one may end up further along than the other.

## Other tasks
- **T-7802 (in flight) lands first.** It edits the same two files (`wasm/stations.rs`, `wasm/tests/reach_tests.rs`), but none of the functions here. Shared and only read by us:
  `END_PAD`, `carry_platforms`, `loose_end_reached`, `end_slide`. T-7808 comes after T-7802 too and doesn't meet this one.
- **Stops and waypoints:** waypoints have no length; nothing to match.

## Production files
- `trainworld/sim/src/track/net/stations.rs#check_anchor#span_obstacles#platform_shift`
- `trainworld/sim/src/track/wasm/stations.rs#end_shift#end_kept_op#slide_op#end_slide#trim_terminus#reached_crossovers#clear_crossovers#lengthen_op#resize_op`
- `trainworld/sim/src/track/net/spread.rs#spread_group#least_curve`
- `trainworld/sim/src/track/wasm/edits.rs#run_move_nodes`
- `trainworld/sim/src/track/world/history.rs#has_other_cost_op`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t7818_a_longer_platform_takes_the_side_with_room`
- `trainworld/sim/src/track/wasm/tests/answer_tests.rs#t7227_longer_platform_drops_blueprint_crossover`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#branch_off_a_station`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`

New in these files: `least_curve`, `span_obstacles`, `platform_shift`, `slide_op` and the `t7818_...` test. No app file.

## Tests and done command
**One new test, E31's fifth**, `t7818_a_longer_platform_takes_the_side_with_room`, on `terminus_track` and `terminus_line` in `reach_tests.rs`. Rows: another station, a branch,
a ramp, a flat crossing, a track end 10 m away, and a crossover with automatic crossovers off, each on one side. Each row must show:
- the edit is taken, the new platform covers the old one, and the middle moved no further than the obstacle asks
- the price quoted is the price charged, and a blueprint edit undone gives back the same save
- one row with an island by a branch: the curve closes before the branch
- one row where the middle crosses a joint under a running line, once toward the line and once away: the line still runs, and the quote does no `Scan::TotalCost`
- one row where a blueprint station slides from a planned piece onto a built one, over a running line's turn: the line gets its waiting crossover, as when a station is placed there
- one row blocked on both sides: refused, naming the far obstacle, nothing moved

**Expected results this plan changes, and no others:**
- `edit_table_tests.rs` `branch_off_a_station`, "branch and lengthen", the 30 m joint: refused today because "the fixed middle puts the longer platform 10 m past the turnout"; now taken.
  The new end is no nearer the turnout than today's. If a shape with spread tracks is still refused there with `NoRoomToSpread`, stop and report it.
- `answer_tests.rs` `t7227_longer_platform_drops_blueprint_crossover`, part 3 (automatic crossovers off): the other side is free, so it would now be taken. Add an obstacle there; the refusal stays as expected.

Any other changed result is a question, not an edit. Must pass untouched: the four tests E31 names, and `t6315_automatic_crossovers_off_keeps_the_planned_junction`. If a row's
shape doesn't reproduce a refusal on master in 2 runs, stop and report the shape needed.

Commands (the ones T-7802's plan lists as allowed for a worker):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes can move)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- one `node trainworld/checks/play.mjs` run: a station with a branch near one end, click +, one screenshot
- `node trainworld/checks/gates.mjs --change feature`

No benchmark. Changelog, one item: "Stations can be made longer when only one side has room. The platform grows toward that side."

## Estimate
75 to 90 min, Gemini Neon (sim only). Launch to landing of the nearest tasks: T-6728 (the middle moves across joints) 70 min, T-6492 71 min, T-7002 60 min, T-6340 102 min.
Safe stop: after step 1, which changes no answer.

VERDICT: simplest
