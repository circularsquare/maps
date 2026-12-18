# T-6904 plan: snap beside near station boxes keeps the start's side

**Call made mid-build, 12-18 07:45 (orchestrator, to t6904):** Opus review (notes/T-6904-review.md on master): FIX, 1 finding, PLAN CHANGE accepted: in beside_pieces, at each node order the far-side legs by track count as now, then break ties by rank toward the start's side (beside_pieces takes the start's side, which beside_start and beside_ends already compute from along), so of two parallel legs the walk follows the one nearest the start and the line never sits on the far side of another leg. Add one test: a double splitting at J1 into two parallel doubles that rejoin at J2, start beside the trunk west of J1 on the north side, end past J2: the route is beside the north leg and crosses nothing. Do not weight the walk by metres (the fewer-pieces bypass case stays as it is; say so in your report). Then remove any debug prints from the tests, run the full suite (agent_cargo.py test --full) and the gates (gates.mjs --change fix), and report. General rule: ask before an expected result, a loosened check or a rule changes; everything else you fix and carry on.

**Call made mid-build, 12-18 07:53 (orchestrator, answering t6904's question 1):** Option 1, with the Leeds test removed: fold the parallel-legs case into t6904_beside_past_a_branch_keeps_the_start_side (one test, two shapes; R6 keeps its current five). t6904_her_leeds_regent_st was a one-off confirmation on her save: delete it and write its result (the run, every vertex outside Regent St at 37.3 plane units, start matching beside_start) in notes/T-6904.md. No other R5 or R6 tests change. Question: "gates.mjs --change fix refuses two new track tests (t6904_her_leeds_regent_st and t6904_beside_parallel_legs_picks_start_side) because neither is named in docs/track-rules.md, while R5 and R6 are already at the 5-test cap (I already replaced beside_ends_inside_a_curve with t6904_beside_past_a_branch_keeps_the_start_side in R6). Options: (1) fold the parallel-legs case into t6904_beside_past_a_branch_keeps_the_start_side and replace one test in R5 or leave t6904_her_leeds_regent_st for orchestrator gate override; (2) replace two existing tests in R5/R6 with the two new ones; (3) leave docs/trac"

Written 12-18 against master 51e03f553. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or
`docs/`. Read only; nothing was built or run except `diag_report.mjs`.

**T-6905 has a different cause.** Her "like 12 m" is `beside_gap`'s floor: `BESIDE_SPACING` 12 m and `BESIDE_CLEAR_M`
8 m in wasm/beside.rs (and the app's copy `BESIDE_SPACING_M` 12 in app/src/map/toolParts.ts), whatever spacing she
set. This plan changes which run `beside_gap` measures, not its formula. Both edit wasm/beside.rs, in different
functions: land in either order, with a small rebase for the second.

**Goals:** no goal is made less true. No new refusal: the one fallback that can refuse (`BesideNoRoom`, already
missing from Track 4's list) keeps checking exactly the pieces it checks today (see "Changes").

## Her case, and the cause
- Her save: `C:\Users\anita\Downloads\trainsworld-leeds-day-2.save` (6:38 pm, Leeds). There are no diagnostics from
  that session: the newest diagnostics (33) is a 1.7 MB save from 4:25 pm, another city.
- Her shots (artifacts/trainworld/review/playtest-2026-12-17-evening/her-4.png, her-5.png): the start square sits on
  the station box's north edge, about 12 m north of the track, where `beside_start` puts a start. The ghost runs
  straight from it, across the track near the box's east end, and on along the inside of the curve, while the pointer
  is outside the curve.
- **Cause.** Two runs of track are read as one. The app sends two pieces (`routeReq`, app/src/map/trackDraw.ts):
  the piece the start was clicked beside (`beside_from`) and the piece the pointer is beside (`route_beside`).
  - `route_op_placed` puts the start on the line beside the run through the start's piece
    (`beside_start` -> `beside_run(from, from)`), on its own side: north, correct.
  - `beside_ends` then builds the whole route along the run through the end's piece only (`beside_run(eb, eb)`).
  - `run_through` stops at any node with more than two piece ends: a crossover, branch or passing track. Station ends
    are where those are, hence "fine if i dont go near station boxes".
  - So the start is not level with the run it is measured against. `geom::project` clamps it to that run's end, and
    `along` takes its side from the end tangent extended backwards. Past a station that arcs (Regent St bulges north),
    the extended tangent runs north of the track and the start reads as south. `side` flips to the inside.
  - Because the start is not on that run's line, `pinned`/`exact` fail and the route "comes in" straight from the
    start. The never-across check (`crosses`, T-1895) only knows the end's run, so the straight leg through the
    station track passes. That is the "straight line through the existing track".
  - The same split also gives the start `beside_gap(from)` and the route `beside_gap(eb)`, which differ when the two
    runs' widest pieces differ.
- To be confirmed first on her save (step 1 below); it is the only reading of the code that needs a station box.

## Simplest model and invariant
- **Invariant: a route drawn beside track is placed, measured and checked along one run of track, the one that holds
  both the piece its start was clicked beside and the piece its end is beside.** Its side is the start's side of that
  run; gap, jogs, never-across check and shared bundle all come from that same run.
- `beside_run(ea, eb)` already takes two pieces and returns None when they are on different runs; every caller passes
  one piece twice. The fix gives it its meaning: the run through `ea` when it holds `eb` (today's case, unchanged),
  else the run joining `ea` to `eb` across the branch nodes between them.
- **Joining walk:** from `ea`, piece to piece, passing a node only from one side to the other (a train's move, as
  `run_through` checks with `side`), breadth first so the fewest pieces win, at most `BESIDE_WALK` pieces. At a node
  the pieces with more tracks are tried first, so a crossover single is taken only where nothing else carries on.
  The chain found is then extended outward at both ends through plain joints exactly as `run_through` does (that
  outward step becomes one helper both use). Not found: the run through `eb` alone, as today.
- **Why nothing simpler works:**
  - Taking the side from the pointer when the start is past the run's end fixes the side but not the route. The
    straight leg from a start beside an arcing station to a line past it still crosses the station track. And where
    the leg crosses the run, every turn-in fails and the fallback refuses (`BesideNoRoom`): a wrong-side route would
    become a refusal, making Track 4 less true. Rejected.
  - Letting `run_through` carry on through every branch on the piece with most tracks needs no target. But it changes
    every beside route's run and gap, including routes nowhere near a branch, and picks blindly at a Y whose two legs
    have the same count. The walk toward `eb` acts only when the two pieces are on different runs.
- **Track rules:** 0 rows added, 0 removed. No row covers snap beside; the precedence's line 1 (the player's act: the
  side clicked) and R5/R6 (whose checks already name `beside_start_stays_put` and `beside_ends_inside_a_curve`) are
  what it follows. R6's check column gains the new test.

## Changes
- **wasm/beside.rs**
  - `beside_run(ea, eb, scaled)`: as above. Today's (ea, ea) and same-run calls give exactly today's answer.
  - `run_through`: its outward walk through plain joints moves into a helper that the joining walk reuses at both
    ends of its chain.
  - `beside_gap(eb, tracks)` takes the start's piece too, and measures `run_outer` over the joined run.
  - `beside_start(ends, from, spacing)` takes the end's piece (`route_beside`, or `from` when the end is not beside
    track), so the start is placed on the joined run's line.
  - `route_op_placed`: passes `beside_from` and `route_beside` to `beside_gap` and `beside_start`.
  - `beside_ends(ends, eb, spacing)`: builds `f` from `beside_run(beside_from or eb, eb)`. The side rule is unchanged:
    a start that is pinned is now level with the run, so `sign(pa.1)` is its real side and `exact` holds.
  - The doc comments on `beside_ends`, `beside_run` and `BESIDE_WALK` say "the run holding both pieces".
- **wasm/route.rs `route_op_plain`:** the gap from the same pair. The check after `beside_ends` (`crossed` with the run
  it returns) now covers the joined run, so a beside route through the start's stretch is let go. The fallback for "no
  clean line" uses `beside_run(eb, eb)` only, dropping `followed` (today they are the same run), so its `BesideNoRoom`
  refusal sees the same pieces as today.
- **docs/track-and-service.md** "A route beside track": "the run of track through `to_edge`" becomes the run holding
  the start's piece and `to_edge`, joined across branches between them when they differ.
- **docs/track-rules.md** R6: the check column adds `wasm/beside_tests.rs` `t6904_beside_past_a_branch_keeps_the_start_side`.

## Readers, from a search (owner: `TrackApi` in wasm/beside.rs)
- `beside_run`: beside.rs:39 (`beside_ends`), :161 (`beside_start`); route.rs:235 (fallback).
- `run_through` (beside.rs's own, private): beside.rs:183, :212. ways.rs:352 has a separate `run_through` for ways
  (:503, :521, :534); not touched.
- `beside_gap`: beside.rs:146; route.rs:209; beside_tests.rs:21.
- `beside_start`: beside.rs:146. `beside_ends`: route.rs:218. `route_op_placed`: draw.rs:212, :735; tests/answer_tests.rs:7.
- `beside_from`: wasm.rs:158, :437; beside.rs:64, :146-149; draw.rs:426 (set from the app's pair,
  app/src/workers/clockEdits.ts:823, built by `routeReq` in app/src/map/trackDraw.ts:275-278).
- Tests passing one piece twice, unchanged in meaning: bundle_tests.rs:49, :74, :92; station_join_tests.rs:266, :323;
  beside_tests.rs:24, :36, :58.

## Deletes
- `followed` in `route_op_plain` (always the same run as the fallback's own `beside_run(eb, eb)`).
- The second copy of the plain-joint walk, once `run_through` and the joining walk share it.

## What the player will see
Drawing with Snap beside from a start beside one stretch of track to a point beside the next stretch, past a station
end, crossover or junction, now follows the track on the start's side all the way, as it already does away from
stations. In her Leeds case the new track runs along the north side of Regent St and on around the outside of the
curve. A route whose start and end are on track that doesn't connect behaves as today. No new control or text.
Changelog: one item, area track, `--fix`: "Snap beside no longer crosses the track to its far side near stations."

## Not asked for (out of the build unless she says yes)
- Past a junction, the line beside can now cross the branch leg if the branch leaves on the line's side: a flat
  crossing, as any drawn track makes. Should it stop short of the branch instead?
- `BesideNoRoom` ("no clean line beside") is a refusal that Track 4's list doesn't name, from before this plan. File a
  task to lay the drawn route in that case instead?
- A start on open ground past the end of the track it's beside still takes its side from the track's end direction.
  Use the pointer's side there instead? It can turn a wrong-side route into a refusal, which is why it isn't in here.

## Edit time
No whole-world scan. The joining walk runs only when the two pieces are on different runs, at most `BESIDE_WALK` (400)
pieces, a few times per preview (placement, gap, `beside_ends`, `route_op_at`'s retries), next to the `fit_in` of the
run that each of those calls already does. `spread_all` stays cached. No new per-edit or whole-save work.

## Derived state
None. The run is worked out from the stored pieces on each call. Every caller passes the same pair, so they all get
the same run.

## Production files
- trainworld/sim/src/track/wasm/beside.rs#beside_run#run_through#beside_gap#beside_start#beside_ends#route_op_placed
- trainworld/sim/src/track/wasm/route.rs#route_op_plain
- trainworld/sim/src/track/wasm/beside_tests.rs#t6904_beside_past_a_branch_keeps_the_start_side#t6904_her_leeds_regent_st
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md

## Steps, tests and stop rules
1. **Her save first.** The orchestrator copies her save to
   `artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save` before launch and lists it under "Her saves" in
   docs/test-scenes.md. `t6904_her_leeds_regent_st` (`#[ignore]`, loaded with mend_tests.rs `save_net`, as
   `t6551_her_berlin_save_node1` loads Berlin):
   - Find Regent St (`station_named`) and the piece under it.
   - Print `run_through` of that piece, and the piece ends at its two end nodes.
   - Preview a route with Snap beside from open ground 20 m north of the station's middle to a point 20 m outside the
     first piece past the run's east end.
   - Must show: every preview vertex on the start's side of the track, and the start where `beside_start` put it.
   - **Stop rule:** if Regent St's run already reaches the curve east of it on master, the cause is not this one: stop
     and report the printout.
2. **Standing test** `t6904_beside_past_a_branch_keeps_the_start_side`, in beside_tests.rs, built with scenes.rs
   `Build`, shaped like her Regent St:
   - Double track on a gentle arc bulging north, then a right-hand curve; a 120 m station on the arc.
   - A double branch leaving south between the station and the curve, laid as `y_junction` lays its branch, so a node
     with three piece ends sits between the start's piece and the end's.
   - Start on open ground north of the station; end beside the curve on its outside.
   - Must show: the preview is accepted; every vertex is on the outside at the gap within 0.05 m; the start is where
     a start-only preview put it; the route crosses neither run.
   - It must fail on master. **Stop rule:** if two shapes both pass on master, stop and report them.
3. The fix, then the existing beside, bundle and station-join tests unchanged.

Done command (Neon; all already allowed):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6904_her_leeds_regent_st -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`

Budget: "Trip figures, sim" row without `--full`. The service is untouched, so no NYC figure diff is needed. No WASM
build or game run is needed for the change; one 8800 look at Regent St after landing is hers.

## Builder and estimate
- **Builder: Gemini Neon** (the change is all in sim/).
- About 120-160 lines with the two tests. Similar landings: T-6318 (+141/-102, beside bundles, about 35 min from
  launch to its review), T-6957 (+247/-135). **Estimate: 60-75 min**, or about 20 min if step 1's stop rule fires.
- No open tree touches beside.rs, route.rs or beside_tests.rs. tw/t5900 edits docs/track-and-service.md (another
  section, so only a text rebase). T-6905 edits beside.rs's `beside_gap` formula (see the top).

VERDICT: simplest
