# T-7818 plan: a longer platform grows toward the side with room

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
  - a junction the station's track curve closes before: the shortest curve that push may have (`throat.rs` `min_radius_s_len`, as `spread_group` takes it), only
    where today's stored push has its curve starting at the platform's end on that side.
- **A shorter platform** shrinks equally at both ends. One within 4 m of a loose end keeps that end, as today: otherwise a terminus would come off its end.
- **Nothing fits:** the platform is tried as far from the nearer obstacle as `h` allows, so the refusal names the one on the other side. That is what E31 does now.
- **Why nothing simpler works:** trying "all to one side, then all to the other" costs up to three trials a station and moves platforms further than needed.

**Track rules: 0 rows added, 0 removed, E31 rewritten in place.** Needs Anita's OK (`--rules-ok`). 28 words:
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
- Hovering + could show on the map where the longer platform will go, and its price. Would she like that? (App work, a task of its own.)

## Edit time and derived state
- One more walk per station, next to a trial that does several. The list of flat crossings is read once more per piece covered, as `check_anchor` does. No whole-world scan in a loop.
- **Still one trial a station.** Big save, longest line (166 stations, all to 400 m): 9 to 11 s on master (T-7675, about 60 ms a station). This adds only the walk to that, and
  step 3 keeps joints from bringing back whole pricing. The typical save's longest line was never measured; at the same rate 30 stations take about 2 s.
- **Derived state: none.** The shift lives for one call.

## Landing 2: a crossover stays where it is when the other side has room (own task, after this one)
- Order in track-rules.md: existing things staying put (2) come before the cheapest automatic choice (3). So growing toward the free side goes first, moving a crossover second.
  It also saves the player the price of a new one.
- `lengthen_op` first asks `platform_shift` with crossovers as obstacles, built ones under a blueprint station too. If that fits, no crossover is touched. If not, landing 1's path.
- E32 rewritten in place, 23 words, needs her OK:
  > With automatic crossovers on, a longer platform that fits nowhere else removes the crossovers it reaches and re-lays the lines that used them.
- Why apart: about six tests lengthen over a crossover with the other side free (five or so `t7329_...` in `wasm/tests/reach_tests.rs`, `over_a_crossover` in
  `wasm/edit_table_tests.rs`). Each needs an obstacle on the free side to keep testing what it tests. Between the landings crossovers behave as today. 45 to 60 min, Neon.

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
- `trainworld/sim/src/track/world/history.rs#has_other_cost_op`
- `trainworld/sim/src/track/wasm/tests/reach_tests.rs#t7818_a_longer_platform_takes_the_side_with_room`
- `trainworld/sim/src/track/wasm/tests/answer_tests.rs#t7227_longer_platform_drops_blueprint_crossover`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#branch_off_a_station`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`

New in these files: `span_obstacles`, `platform_shift`, `slide_op` and the `t7818_...` test. No app file.

## Tests and done command
**One new test, E31's fifth**, `t7818_a_longer_platform_takes_the_side_with_room`, on `terminus_track` and `terminus_line` in `reach_tests.rs`. Rows: another station, a branch,
a ramp, a flat crossing, a track end 10 m away, and a crossover with automatic crossovers off, each on one side. Each row must show:
- the edit is taken, the new platform covers the old one, and the middle moved no further than the obstacle asks
- the price quoted is the price charged, and a blueprint edit undone gives back the same save
- one row with an island by a branch: the curve closes before the branch
- one row where the middle crosses a joint under a running line, once toward the line and once away: the line still runs, and the quote does no `Scan::TotalCost`
- one row blocked on both sides: refused, naming the far obstacle, nothing moved

**Expected results this plan changes, and no others:**
- `edit_table_tests.rs` `branch_off_a_station`, "branch and lengthen", the 30 m joint: refused today because "the fixed middle puts the longer platform 10 m past the turnout"; now taken.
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
