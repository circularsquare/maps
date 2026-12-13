**Mid-build call (orchestrator 4, 12-13, from artifacts/trainworld/claude-reviews/t6392-review.md):** the old-save migration also repairs: `derive_legacy_runs` calls `serve_unserved` for non-exact lines before its own check (migrate_runs.rs), so a migrated line never loses run 1. The optional PLAN CHANGE (repaired stop in both runs) is not taken: the stop goes in run 1 only, as planned.

# T-6392 plan: the line check refuses a stop neither run serves

Written 12-13 against master 2c2a5979c (T-6361 landed: rule (b) in world/load.rs). Sources: notes/T-6361-diag2.md and
the code. Nothing run; the count below is step 0 of the build. Paths under `trainworld/sim/src/track/`. Rows enforced:
R18 (a line's stops are in two runs); I1/I2 unchanged.

## What is true today (read from code)
- **Stops are derived from runs.** `runs.rs` `LineData::sync_stops` is the sole writer of `stops` from `runs`, and
  `net/edit.rs` `set_line` calls it for every rail line (:382). After any edit, every stop is in run 0 or run 1 by
  construction. A stop in neither run can only exist in state that never went through `set_line`: a line loaded as
  saved (world/load.rs `reload_with`, the `kept` branch :62 `continue`s without `set_line`), or a candidate checked
  before it is set.
- **The check fills the gap.** `net/validate.rs` `check_route_with` reads run 0 as `run_nodes` (:400), which puts the
  station itself where a run has no stop, and the return as `routed_back_stops` (runs.rs:1068, the same fill). `ones_of`
  (runs.rs:765) lists only stops in exactly one run, so a stop in neither is checked as a stop of both.
- **The sim fills it the same way.** `service/build.rs` `build_line` reads `run_nodes` (:341) and the same back stops,
  and passes a stop only where the arriving track has no platform (`run_passes_as`). So trains do stop there, both ways.
- **What is wrong for a player:** the stop is served, but it is missing from both runs, so the next edit to that line
  (any `set_line`) drops it from the line's stops without a word (`sync_stops` rebuilds `stops` from runs). Panels that
  read runs directly (platform rows, `runs_plats`) also don't show it.

## The weighing asked for
A stricter check alone turns such a line into a stopped (broken) line at load: `kept` fails, the forward check passes,
both runs are non-empty so the fill branch is skipped, `on_track`'s re-route syncs the stop away so `routed.stops !=
stops`, and the line keeps its stored runs and fails `check_line` in `derive`. That is worse for the player than today,
where trains run and stop there; today's harm (the stop vanishing at the next edit) is real but quieter and later.
**Recommendation: land the check together with a load repair that puts the stop into a run, so no saved line stops.**
The check then guards every later load and candidate, and a line in this state can't pass quietly again.

## Simplest model and invariant
- **Invariant: where a line has both runs, every stop in its stop list is served by run 0 or run 1 (`runs.rs`
  `stops_at`).** Runs are the truth (T-5416); `stops` is their derived view.
- Load half: a stop of a simple (non-exact) line that neither run serves goes into run 1 at its place in reverse stop
  order as an Auto stop, once before anything checks the line at load and again where the fill builds run 1: exactly
  T-6361's rule (b), made one helper and applied to every simple line with both runs, not only the fill branch.
- Why not derive `stops` from runs at load for every line (no check needed)? `sync_stops` would drop the stop from the
  line, losing a stop that is served today; and setting every line at load is whole-save work on every load, inside
  `reload_with` and the save reader (wasm/saves.rs `load`, held by tree t6336b). Repair-then-check touches only the
  lines in this state.
- Scope of the check: only where both runs are stored (`!runs[1].is_empty()`, not `exact_closed(&runs[0])`, the guard
  `ones_of` already uses) and in the two-run check (`!once`). The load's forward-only check (load.rs:66, `once` true,
  run 1 often still empty) must not fire: with run 1 empty every stop outside run 0 would look unserved, `forward`
  would fail, and Korea 23 would lose the stored run 0 that T-6361 keeps.

## Step 0, first 20 min: count on the held saves
Temporary ignored test in `wasm/mend_tests.rs` (removed before reporting): load each save with `load_real` (the repo's
`T-007-real-nyc.save` and `T-6111-helsinki-day105.save`, `tallinn-repro-day77.save`, and every save in
docs/test-scenes.md "Her saves" table that exists on disk; Korea day 1737 through `--save`, orchestrator under the core
hold, about 270 s). For each rail line not broken after load, with both runs stored: the stops `stops_at` finds in
neither run, and whether the line is exact. Print save, line, stops; the counts go in notes/T-6392.md.
- Expected from the code: 0, since `set_line` syncs and T-6361 (b) covers the fill branch.
- Decision: 0 lines, or only simple lines: build both halves as below. Any exact line: stop and report (the repair
  covers simple lines only, as (b) does; an exact line would be stopped by the check).

## Changes
- **net/validate.rs `check_route_with`**: after both runs pass `check_run` (so the more specific stop and path issues
  of T-4374 still win), where the scope above holds, a stop in `stops` that `stops_at` finds in neither run is
  `Issue::StopsOffPath { line }` (an existing issue: no new player text).
- **runs.rs**: a small helper `serve_unserved(runs, stops)` (name the worker's) holding rule (b)'s insertion: each stop
  neither run serves goes into run 1 at its place in reverse order, `RunStop::auto`.
- **world/load.rs `reload_with`**: (b)'s loop (:75-84) becomes the helper call; the same helper runs once for every
  simple line with both runs (`!d.exact && !d.runs[1].is_empty() && !exact_closed(&d.runs[0])`) right after
  `migrate_runs` (:50) and before `keep_backs` (:52), since `keep_backs` already checks lines through
  `check_route_with` (perdir.rs:698, :701). A line it changed is set with `set_line` and ORed into `fill_ops`; untouched
  lines are not set again. `set_line` keeps `line_back` as given (edit.rs:399), which is right: a stored back's stops
  already list the station where run 1 had no stop (the `routed_back_stops` fill), so it agrees with the repaired run.
- **Docs**: track-rules.md R18, code cell gains `net/validate.rs` `check_route_with`, `world/load.rs` `reload_with`;
  test cell the two tests. Wording unchanged. DECISIONS.md: none (no lie added).

## Readers (`git grep` on master 2c2a5979c)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `check_route_with` (validate.rs:393) | validate.rs:315 `check_line`; world/load.rs:62 (`kept`), :66 (forward, `once`), :96 (routed), :319, :349 `settle_lines`; perdir.rs:698, :701 (`keep_backs`); save/migrate_runs.rs:114; wasm/onetrack.rs:223 (`autofill_in` output), :268 (`plan_removal_ops` output); tests plats_tests.rs:272, tests/route_tests.rs:340 (`exact_closed`, unaffected), world/impact_tests.rs:848 | net/validate.rs |
| `check_line` (validate.rs:308) | net/derive.rs:306 (`line_broken`), validate.rs:49, :79; loops.rs:483, :500; passing.rs:456, :467, :530; world/impact.rs:210-308; world/load.rs:367, :403; world/reroute.rs:359, :368; wasm/turns.rs:128 | net/validate.rs |
| `run_nodes` (runs.rs:845) | validate.rs:400; service/build.rs:341; net/paths.rs:153; perdir.rs:528, :680, :682; vias.rs:298; runs.rs:1072; wasm/detour.rs:72; wasm/lines.rs:654, :787, :1480; wasm/polylines.rs:288; wasm/route_search.rs:143, :185, :187, :215; wasm/vias.rs:233 | runs.rs (unchanged) |
| `ones_of` (runs.rs:765) | runs.rs:1056 `run_rules`, :1099 `write_line_views`; wasm/lines.rs:485; wasm/tests/util.rs:124 | runs.rs (unchanged) |
| `stops_at` (runs.rs:1017) | wasm/lines.rs:284, :299, :317 | runs.rs |
| `sync_stops` (runs.rs:1024) | net/edit.rs:382 `set_line`; net/cycle.rs:186, :225; passing.rs:416; wasm/lines.rs:415; wasm/onetrack.rs:225; wasm/platforms.rs:481, :499, :513; world/impact.rs:310 | runs.rs (unchanged) |
| rule (b) loop (world/load.rs:75-84) | `reload_with` only | world/load.rs |

`settle_lines` :349 checks `d.stops` against `d.runs` of a candidate: if a test shows it unsynced there, that is the
check doing its job on a real disagreement; stop and ask rather than widen the scope.

## Deletes
Rule (b)'s inline loop in `reload_with` (moved into the helper). The temporary count test.

## What the player will see
Nothing on a save that loads fine today. A line saved with a stop missing from both of its trips now loads with that
stop on its way-back trip, so the stop stays on the line after the next edit instead of quietly falling off it. Should
any line ever reach that state again, it shows as not running with a reason instead of passing as running. No
changelog item (no player met it: expected count 0); if step 0 finds lines, area lines, `--fix`: "Lines from older saves
no longer lose a stop the next time they are edited."

## Edit time
The check adds one pass over the stops against the run stops per `check_line` (tens of stops, no world scan). The load
adds the same pass per line once, and `set_line` only for repaired lines. No cache skipped. Derived state: `stops`
stays derived from runs (`sync_stops`); the repair makes stored state agree before anything reads it.

## Tests, first failing on master
- `runs_tests.rs#t6392_a_stop_in_neither_run_fails_the_line_check`: scene `double_line()` (West, Mid, East); take Mid's
  stop out of both stored runs in `net.line_runs`, stops left as they are (the shape Korea 23's save had, which only a
  decoded save produces). `check_line` is `StopsOffPath`. Master: Ok, so it fails.
- `save/tests.rs#t6392_a_saved_stop_in_neither_run_loads_in_run_1`: the same state encoded and loaded the way the
  file's round trips do (`encode`, `decode`, `TrackWorld::loaded`): the line is not broken, Mid is in run 1 at its place,
  every stop is in some run, `check_line` Ok. Master: Mid in neither run, so the run assert fails.
- Unchanged and must pass: `wasm/mend_tests.rs#t6332_korea_old_lines` (Korea 23, run 0 kept; orchestrator, `--save`).

Done command: `agent_cargo.py test t6392`, `test runs_tests`, `test save`, `test mend_tests`, `test --full`, Korea
`t6332_korea_old_lines` with `--save -- --ignored` (orchestrator), `node trainworld/checks/gates.mjs --change fix`.
Stop rules: step 0 finds an exact line; any test fails other than the two new ones on master (stop and ask); Korea's
`stopped` list differs from master's in the same run. Budget: "Trip figures, sim" (load path; orchestrator's NYC figure
diff at landing, expected unchanged).

## Production files
- trainworld/sim/src/track/net/validate.rs#check_route_with
- trainworld/sim/src/track/runs.rs#serve_unserved
- trainworld/sim/src/track/world/load.rs#reload_with
- trainworld/sim/src/track/runs_tests.rs#t6392_a_stop_in_neither_run_fails_the_line_check
- trainworld/sim/src/track/save/tests.rs#t6392_a_saved_stop_in_neither_run_loads_in_run_1
- trainworld/docs/track-rules.md (R18 code and test cells)

Overlap: none with open trees (t6336b holds wasm/saves.rs `load` and wasm/mend.rs, not world/load.rs; t6283c and t6314
share nothing). If tree t6345 (world/load.rs, per T-6313-plan) is still open at launch, wait for it.

## Estimate
About 65 min: step 0 20 (plus the orchestrator's Korea load), check 10, helper and load 15, tests 20. T-6361's build
was 12 min for the six-line (b); this is wider. One landing. Builder: Gemini Neon (or Astra, as T-6361).

## Check findings (notes/T-6392-check.md, Neon, checked against master)
- Taken: the load repair moves ahead of `keep_backs` (right after `migrate_runs`), with the scope guard, ORed into
  `fill_ops`. Real: `keep_backs` checks lines through `check_route_with` before the per-line loop, and `set_line`
  copies `back` as given (edit.rs:399), so the plan's "line_back follows" was wrong; the stored back already agrees.
- Taken: the new check goes after `check_run`, so `StopNotStation`, `StopTwice`, `LineStops` and `LinePath` still name
  the problem first.
- Taken: the missing readers (onetrack.rs:223, :268, both checking freshly synced output; impact.rs, load.rs:367,
  :403, reroute.rs, turns.rs:128 for `check_line`; three test callers) added to the table. None changes the design.

VERDICT: simplest
edit time ok (one pass over a line's stops per check; load repair sets only changed lines)
derived state: stops stay derived from runs; the load repair makes saved state agree once
visible: nothing on today's saves (expected count 0); a stop can no longer fall off a line at its next edit
gaps: exact lines in this state would be stopped (step 0 checks there are none)
