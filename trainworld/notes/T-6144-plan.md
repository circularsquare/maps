# T-6144 plan: clicking a passed platform adds a stop

**Call from the plan check (orchestrator 8, 12-11; notes/T-6144-check.md, PASS WITH FIXES):** in `runs_tests.rs`, the
`platform_reach` read takes the wrong stride and column: read rows by `REACH_STRIDE` and test the `why` column (index 2),
not `side` (index 0).

Written 12-11 against master aec30a1ff. Diagnosis: notes/quadloop-2026-12-11.md Part A. Ack a-27 is already filed.
Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** a platform click at a station the line stops at moves that stop only where the line's stored route does
  not already pass the clicked platform, arriving that way, without stopping there. Where it does, the click adds a stop
  at that pass, and the route stays as it was. The hover names the same outcome, read from the same function.
- **Model:** nothing new is stored. The route is stored once (R21); whether it passes a platform is read off it with the
  R24 test that already exists (`runs::stand_at`). Step 2 of `plan_click` ("Move") asks that question before it moves.
  When the answer is yes, the click goes on to step 4 ("Add into ONE run"), which already prices the slot where the
  route passes the station (`passed_slots` today; every slot after T-6123). That slot always wins: any other slot keeps
  the old stops in order and adds one, so it costs at least the old round trip plus a dwell, and the pass slot costs
  exactly that.
- **Why nothing simpler:**
  - Dropping Move, so a click always adds, breaks the one-click platform change at ordinary stations (t4773, t5199).
  - Gating on exact lines only adds a second condition for nothing. A simple loop stops at every pass already
    (`every_pass` writes them into its stops), so the check never fires there, and on a simple open line the rule is
    the same rule.
  - Leaving the hover alone: the app guesses "Move the stop to this platform" itself (`movesPick`: another platform on
    that side is lit). On her quad that tag would name a move while the click adds. The sim has to say which it is.
- **One rule for both Move branches.** Step 2(b), a click on the opposite side of a shared end, moves the end. It gets
  the same check, so it is one rule. `passed_slots` only returns slots between two stops, so a turn past a line's end
  never counts as a pass, and ends behave as today.

## Changes
- **wasm/lines.rs**
  - `passed_slots` is split. A new `pass_slots` returns each slot it accepts today, paired with the path entry arriving at
    that pass (`sn.arr[k - 1]`). It keeps every pass, so a slot that passes the station twice appears twice.
    `passed_slots` becomes those positions, deduplicated, with the same result as today. `stopped_at` is unchanged.
- **wasm/platforms.rs**
  - New `passes_unstopped(net, id, d, stop)`: true when `pass_slots` of run 0 (`d.path`) or of run 1 (`net.back_path(id)`,
    when run 1 has stops), for `stop.node`, has an entry where `stand_at(net, &stop.stand(), entry)` is Some. The stand is
    `RunStop::pinned(station, side, place)`, so a station with platforms by track checks the track. A station without
    them checks only the side.
  - New `move_target(net, id, d, station, side, place)`: the (run, index) a click moves, or None. This holds today's step
    2(a) (`find_move` and the pinned-or-not choice between runs) and step 2(b) (the three shared-end cases), in that order,
    unchanged. It returns None when `passes_unstopped` is true. It checks that only after a branch has found its stop,
    so clicks that wouldn't move pay nothing.
  - `plan_click`: step 2 becomes one call. On Some, it calls `pin_with_twin` and returns Add, as each branch does today.
    Steps 1 and 3-4 are untouched.
  - `platform_reach`: each row gains a sixth number, `moves`: 1 when the row is unlit and `move_target` is Some. A new
    `pub(crate) const REACH_STRIDE: usize = 6` sits beside `NO_PLACE`, and the doc comments on `PlatReach` and
    `platform_reach` name the field.
- **app/src/map/stopMarkers.ts**
  - `platReach` keeps 4 numbers, `[why, from, to, moves]`. `askPlatReach` reads rows of 6; the TS literal gets a comment
    naming `REACH_STRIDE`.
  - In `words`, the `movesPick` guess goes. The tag reads Move when the row's `moves` is 1, through a small getter beside
    `platReachOf`. Lit rows and refused rows are as today.
- **Reach readers move to stride 6, through `REACH_STRIDE`:** her_cases_tests.rs `clicks_respected`; runs_tests.rs
  `t5475_previews_leave_the_game_as_it_was` (it reads `chunks_exact(3)` today, which is already wrong: see the end) and
  `t5416_exact_clicks_from_zero_stops_as_the_app_reads_them`; exact_tests.rs
  `t5348_passed_through_return_platform_and_reach_parity` (two places), `t5407_broken_exact_stop_removal_recovery_and_reach_invariant`
  and `rows_match_clicks`; plats_tests.rs `reach_rows`.
- **Docs**
  - docs/track-rules.md, "Line routing, cycles and stops", a new row with the next free R number (R65 today): "A click on
    another platform of a station the line stops at, arriving the same way, moves that stop there; where the line already
    passes the clicked platform that way without stopping, the click adds a stop at that pass." Kind rule. Code:
    `wasm/platforms.rs` `move_target`, `passes_unstopped`; `runs.rs` `stand_at`. Check: the two tests below.
  - docs/track-and-service.md "Platform stops": the sentence "A click on another moves the pick" gets the exception.
  - docs/ui-building.md, the Pick platforms paragraph: "a click on another moves the line there" gets the same exception,
    and the tag reads Move where the sim says the click moves.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `passed_slots` | wasm/lines.rs:1584 | lines.rs:1620 (`stopped_at`); platforms.rs:981 (step 4 `shortlist_run`; T-6123 deletes this call) |
| `stopped_at` (unchanged) | wasm/lines.rs:1615 | lines.rs:361, :941, :1470; platforms.rs:914 |
| `stand_at` (read only) | runs.rs:49 | net/cycle.rs:648; runs.rs:701, :703; cycle_tests.rs:545-554; runs_tests.rs:900-902 |
| step 2 of `plan_click` | wasm/platforms.rs:834-890 | `platform_stop` :257; `can_platform_stop` :756 (dry run); new: `platform_reach` :163 |
| `platform_reach` rows (stride 5) | wasm/platforms.rs:175-181 | app/src/workers/clockQueries.ts:25 -> app/src/map/stopMarkers.ts:519-520; her_cases_tests.rs:32; runs_tests.rs:179, :514; wasm/exact_tests.rs:1982, :1997, :2180, :2609; wasm/plats_tests.rs:377 |
| `movesPick` | app/src/map/stopMarkers.ts:1096 | :1104 only |

## Deletes
- `movesPick` in stopMarkers.ts `words`: the app's own guess at Move.
- The inline step 2(a) and 2(b) blocks in `plan_click`. They move into `move_target`, so there is no second copy.
- The literal 5 (and the stray 3) in the reach readers above.

## What the player will see
On an exact line, she clicks a platform circle at a station the line already stops at. If the line's trains pass that
platform that way without stopping, a stop is added there: a new visit number on the circle and a new row in the stop
list, in running order. The other stops and the route stay as they were. On her Line 51 that gives four stops each at
Moigu and East Moigu, one per platform. The hover over that circle reads "Add a stop at this platform" (an existing
string). At an ordinary station, and at a line's end, a click on another platform still moves the stop, and the hover
still reads "Move the stop to this platform". It now also reads that for the opposite side of a shared end, where the
click has always moved the end but the tag said Add. No new or changed text. No changelog item: platform clicks and
exact stops are not in the published build (v0.4.7.2).

## Edit time and derived state
- **Edit time ok.** The check runs per click, and only when a Move branch has found its stop. It does one
  `stop_nodes_for` and `match_run` per run, plus one `match_run` per unstopped pass of that one station. That is the same
  work step 4 already does on every Add click. `platform_reach` runs it once per unlit row of the hovered station; it
  already runs a whole dry click per row. No scan over the world, lines or stops, and no cache is skipped.
- **Derived state: none.** It reads the stored route and runs.

## Tests
- **New, ignored (her save):** plats_tests.rs `t6144_her_quad_loop_adds_a_stop_per_passed_platform`.
  - It loads `T6144_SAVE` (default `artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`) with
    `mend_tests::load_real`, as `t6098_bastioni_last_stop_round_trips` does. Line 51 is found by `line_name`.
  - The stations come from the save, not their names: those Line 51 stops at more than once in a run.
  - For each, list the platforms its route passes without stopping. Use each `line_path` and `back_path` entry arriving
    there, with `stand_at` and an unpinned stand, minus the (side, place) of its existing stops. This is independent of
    `passes_unstopped`. If there is none, stop and report: the save doesn't show the case.
  - Per platform, it must show:
    - `platform_reach` says why 1 and moves 0;
    - `platform_stop` returns 0;
    - the run gains exactly one stop at that (side, place);
    - every earlier stop keeps its (node, side, place) in order;
    - `line_path` and `back_path` are entry for entry as before.
  - At the end each station has one stop per distinct platform the route passes it on (her four visits, if the route
    passes four). Then one undo per click restores the runs.
- **Extended, normal suite:** plats_tests.rs `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`. Before its
  click, the reach row for `to` says why 1 and moves 1. This keeps the new field and the Move path in the default run.
- **Stop rule:** existing Move tests must pass unchanged: `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`,
  `t4773_a_pick_the_line_s_other_stops_leave_no_way_to_takes_them_along`,
  `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`, `t6019_exact_platform_click_allows_partway_reversal`
  and `t6013_ring_start_station_move`. If one now adds instead of moving, stop and ask with the test and its route
  (CLAUDE.md, a test failing unexpectedly). Don't change its expectation.
- **Fixture:** her save is the only quad loop; no scene in wasm/tests/scenes.rs passes a station twice the same way.
  `quad_stations` (plats_tests.rs:275) is the normal-suite fixture for the Move side.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6144_her_quad_loop_adds_a_stop_per_passed_platform -- --ignored --nocapture`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run (`node trainworld/checks/play.mjs`) on
  the day-107 save: hover over a Moigu circle Line 51 passes without stopping shows "Add a stop at this platform", and
  the click adds the visit.
- `node trainworld/checks/gates.mjs --change fix`
- Budget row: App logic (typecheck plus 1 game run). No benchmarks; routes and figures don't move.

## Production files
- trainworld/sim/src/track/wasm/lines.rs#passed_slots#pass_slots
- trainworld/sim/src/track/wasm/platforms.rs#plan_click#move_target#passes_unstopped#platform_reach#REACH_STRIDE#PlatReach
- trainworld/app/src/map/stopMarkers.ts#words#askPlatReach#platReach#platReachOf
- trainworld/sim/src/track/wasm/plats_tests.rs#reach_rows#t4773_a_click_on_another_platform_moves_the_line_s_end_to_it#t6144_her_quad_loop_adds_a_stop_per_passed_platform
- trainworld/sim/src/track/wasm/exact_tests.rs#t5348_passed_through_return_platform_and_reach_parity#t5407_broken_exact_stop_removal_recovery_and_reach_invariant#rows_match_clicks
- trainworld/sim/src/track/runs_tests.rs#t5475_previews_leave_the_game_as_it_was#t5416_exact_clicks_from_zero_stops_as_the_app_reads_them
- trainworld/sim/src/track/her_cases_tests.rs#clicks_respected
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md
- Read only: runs.rs (`stand_at`), stops.rs (`stop_nodes_for`), wasm/mend_tests.rs (`load_real`).

## Overlap
- **T-6123 (planned, not launched)** rewrites step 4 of `plan_click` and drops its `passed_slots` call. This plan touches
  step 2 and `passed_slots`' body, not step 4. Either order works; whichever lands second rebases text only. The
  pass slot still wins after T-6123, by the bound above.
- Trees in flight (t6114b, t6124, t6135): none listed as touching platforms.rs, lines.rs or stopMarkers.ts. Check
  their diffs at launch.

## Estimate
About 140 lines added and 50 removed: the split, the extraction, the reach field, the app getter, seven one-token reader
edits, one ignored test, one assert and three doc sentences. Nearest finished: T-6029 59 min (+126/-109), T-6122 67 min
(+96/-100), T-6120 34 min (+47/-11) (launches.jsonl to landings.jsonl). **60-75 min, Gemini Neon.** That is above the
diagnosis's 45-60 because of the hover.

## Found on the way
- The hover decides Move itself (`movesPick`), which the diagnosis missed. Without this change it would lie on her case.
  It already lies today for a shared end's opposite side, where the click moves the end but the tag says Add.
- runs_tests.rs:179 reads `platform_reach` in chunks of 3, but rows have been 5 wide since T-5237. Its
  `any_off_line_reachable` reads the wrong columns. `REACH_STRIDE` fixes it here.
- Her day-107 save sits only in a scratch folder (scratch/t6145/fetched). It should be listed under "Her saves" in
  docs/test-scenes.md so it isn't cleaned away (the orchestrator's job).

VERDICT: simplest
