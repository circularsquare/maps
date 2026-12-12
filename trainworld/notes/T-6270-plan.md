# T-6270 plan: a line's loop is judged closed by one rule

Written 12-12 against master 0623a3eb6, read only; nothing here was run. Paths are under `trainworld/sim/src/track/`.
Background: notes/T-6253-diag-line93.md and the "Line 93 diagnosis probe result" in notes/T-6253.md.

## Which rule is right
- **I1's.** A balloon that runs once has no run 1: its "next run" is its own lap 0 again, so the wrap from the lap's
  last entry to its first is a real step a train takes at stop 0.
  - The router builds a lap that way: the close is accepted only when a step out of the last entry is the entry it left
    on (net/cycle.rs `search_one`'s close, :773-781, "closing onto the entry it left on").
  - The router prices it that way: `lap_price` charges the closing turn as the balloon's run-end turnaround
    (cycle.rs:1128, `i + 1 == lap.len() && balloon`). The module doc says the same (cycle.rs:19-20, "a closing step that may turn").
  - track-rules.md E9 (a balloon runs one lap, in run 0 only) and R27 (a train turns back only at a stop, track end,
    lent turn point or past a switch) leave no other way round: a lap whose close is no move, turn or stub turn has
    the train jump from 7189 back to its start.
- **check_line's gap.** `check_route_with` (net/validate.rs) checks the run-0/run-1 join only for open lines
  (:426, `!stops_closed`), and a loop only by `closes_on_track` (:405), which is a Circle-only platform rule (T-4772
  b4) that tests no step at all unless the first stop has 2+ platforms on that side. So no loop's close is checked:
  not a balloon's, not a one-way ring's, not lap 1 of a both-ways ring. I1 (`line_breaks` -> `runs_gap`) checks all of
  them. Line 93 (balloon, runs once, `check_line` Ok, I1 break at its wrap at 7189) is the first case seen.

## Simplest model and invariant
- **Invariant: `check_line(l)` is Ok only if the line's cycle closes by I1's rule; so every line I1 checks (`line_broken`
  false) has no gap.** `line_broken` is already derived from `check_line` (derive.rs:287-290, world/load.rs:36-38), so
  making check_line read I1's rule is enough; nothing new is stored.
- **One owner:** a new `Network::line_gap(runs, path, back)` in invariants.rs, beside `runs_gap`, answers "where does
  this line's cycle not close": `runs_gap(exact_closed(&runs[0]), [path, back or empty])`, which is exactly what
  `line_breaks` computes today.
  - a loop: each lap onto itself; an empty lap 1 has no gap;
  - an open line with a return: run 0 then run 1 as one cycle;
  - an open line with no return: a gap (run 0 alone doesn't wrap onto itself), as I1 and `TrackApi::runs_join` say
    today. The one caller that checks an open line's run 0 alone (world/load.rs:64, `once` with no return) is not
    asked: `check_route_with` skips the close check when `once` and the stops are open.
- **Readers:** `check_route_with` (replacing its open-only `runs_join` block), `line_breaks` (I1), and
  `TrackApi::runs_join` (wasm/turns.rs). The `exact_closed` choice and the wrap rule then live once.
- **Why nothing simpler:** loosening I1 to match check_line would let a train jump, which the router never builds and
  the service can't run. Storing a "closes" flag would be a second copy of something track edits change; the check is
  one pass over the path. Keeping `Network::runs_join` beside `runs_gap` keeps two rules for the open join (plain
  `steps_on` at both joins against `steps_on_at` over the joined runs), which is this task's fault in small.

## Changes
- **invariants.rs**
  - `line_gap` (new), as above.
  - `line_breaks`: calls `line_gap` with its `back_path(l)`. No `line_runs_once` guard is needed: `back_run`
    already returns None for a line that runs once (perdir.rs:723-726).
  - `line_breaks`' detail: "(the wrap onto the next run)" becomes "(the wrap)": on a loop it is the lap's own close,
    and the old words sent the T-6253 diagnosis looking for a run 1.
  - `runs_gap`'s doc names its readers (`line_gap`, the router's cycle settling).
- **net/validate.rs `check_route_with`:** the block at :424-430 becomes one check for every line, skipped while
  `cycle_lenient` (I1 is off then too, invariants_tests.rs:28 and :67) and when `once` on open stops (run 0 checked
  alone, world/load.rs:64; a non-once open line with no return already failed at :413). A `line_gap` hit returns `NoLapBack` when the
  gap is in lap 1 of a closed line, else `NoWayBack` ("trains have no crossover or loop to turn back", the right alert
  for a balloon that can't turn at its first stop). It stays after the one-track check, whose issue says more.
  `closes_on_track` (:405) stays: it is a stricter, different rule (which platform a circle arrives on), and stricter
  than I1 is safe.
- **net/validate.rs `runs_join`:** deleted (see Deletes).
- **wasm/turns.rs `TrackApi::runs_join`:** keeps its empty-path `false`; the rest is `line_gap(..).is_none()` (its own
  `exact_closed` and empty-back branches go, since `line_gap` gives an open line with no return a gap). So
  `write_cycle_runs` (turns.rs:367) still rewrites an open line missing its return, and
  `t5420_load_repair_leaves_unrelated_unjoined_line` (oneleg_tests.rs:1012-1015) still sees `!runs_join`.
- **wasm/mend.rs**
  - `mend_old_cycles`' `open_lap`: a loop whose lap doesn't close is now broken, so `!line_broken && !runs_join`
    never matches. It becomes: `mend_loops`, closed stops, `check_line` is `Err(NoWayBack | NoLapBack)`, and
    `!self.runs_join(l)`. NoLapBack is needed for an unclosed lap 1 of a both-ways ring (levels above `OLD_CYCLES` and
    below `LOOPS_LEVEL`); `!runs_join` keeps out a ring that is broken only for having no lap 1 (:413), whose lap 0
    closes. One widening against master: a ring whose stored lap 1 fails its own run check (:416) also has
    `!runs_join`, so it now gets a mend try on those levels. `mend_one` keeps a mend only when the line then passes,
    else rolls it back, so that line ends as broken as before. The lenient branch needs no change: under
    `cycle_lenient` the new check is skipped, so `ran` still holds and the strict `check_line` after the window closes
    puts line 93 in the mend list, as master did before T-6253.
  - `mend_one`: drop `&& self.runs_join(l)`; `check_line(l).is_ok()` now implies it.
- **Tests**
  - wasm/mend_tests.rs `t5668_old_loops_mends_open_lap`: its premise was the disagreement itself. Setup now asserts
    the balloon is broken with `NoWayBack`; at `LOOPS_LEVEL - 1` it is mended and runs (unchanged); at `LEVEL` it is
    not mended and stays broken, with no `allow_invariant_breaks` needed on `c`.
  - New, wasm/mend_tests.rs `t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken`: same fixture; shows
    `check_line` is `Err(NoWayBack)`, `line_breaks` is empty, and that the line's lap really has a gap
    (`runs_gap(true, [path, &[]])` is Some at the last step), so check_line and I1 now agree on the line 93 shape.
  - invariants_tests.rs `valid_lines_break_nothing`, `i1_quiet_on_crossover_turnbacks`,
    `i1_rejects_parallel_track_jump_and_teleport`, world/impact_tests.rs
    `t5671_open_line_without_partner_return_loaded_with_none_gets_writers_return`: their `Network::runs_join` asserts
    become `runs_gap(false, ..).is_none()` or go where a `cycle_gap` assert beside them already says the same
    (:296, :303).
- **docs/track-rules.md R21:** Code column adds `invariants.rs` `line_gap`, `net/validate.rs` `check_route_with`;
  Check column adds the new test. No rule text changes: the rule (a line stores one full cycle a train runs) was
  always this; check_line now enforces it for loops.

## Deletes
- `Network::runs_join` (net/validate.rs:435), a second copy of the open join rule.
- `TrackApi::runs_join`'s own `exact_closed` and empty-back branches (wasm/turns.rs:448-452); its empty-path branch stays.
- `mend_one`'s `self.runs_join(l)` term (wasm/mend.rs:129); the `!line_broken && !runs_join` form of `open_lap` (:68-69).
- The runs_join asserts at invariants_tests.rs:296 and :303 (their `cycle_gap` twins stay).

## Readers, from a search
- **`Network::runs_join`** (deleted): net/validate.rs:427; invariants_tests.rs:110, :262, :285, :296, :303;
  world/impact_tests.rs:1064.
- **`runs_gap`** (owner of the step rule, unchanged): invariants.rs:191 (`line_breaks`); wasm/turns.rs:453; net/cycle.rs:217,
  :244; wasm/vias.rs:114, :276; world/impact_tests.rs:1022. The cycle.rs and vias.rs calls judge routed cycles before they
  are stored (is_loop passed by the router), not stored lines: they stay on `runs_gap`.
- **`cycle_gap`** (runs_gap's inner step, unchanged): invariants.rs:138, :141; net/cycle.rs:175; perdir.rs:653
  (`partner_offer`: a lap-1 pre-filter that must stay, since under `cycle_lenient` the new check is skipped and
  migrate_runs.rs:176 relies on it); wasm/route_search.rs:67, :128; tests in invariants_tests.rs, stop_edit_tests.rs,
  route_tests.rs.
- **`TrackApi::runs_join`** (reader of `line_gap`): wasm/turns.rs:367; wasm/mend.rs:69, :129 (both go); tests:
  mend_tests.rs:193, :202, :210; balloon_tests.rs:524; spread_tests.rs:1699; turns_tests.rs:100, :309;
  vias_tests.rs:785, :807, :813; oneleg_tests.rs:1015.
- **`check_route_with`** (now also judges loop closes): net/validate.rs:315 (`check_line`); perdir.rs:698, :701;
  save/migrate_runs.rs:114; wasm/onetrack.rs:223, :268; world/load.rs:61, :64, :78, :274, :304; tests plats_tests.rs:272,
  route_tests.rs:340, impact_tests.rs:848. All want "does this line run", so all gain the close check; load.rs:64 passes
  `once` with no return for an open line, which `check_route_with` leaves unjudged as today (the `once` and open gate).
- **`closes_on_track`** (kept): net/validate.rs:405; exact_tests.rs:1918.
- **`line_breaks`**: wasm/invariants.rs:25, invariants_tests.rs:34, :70 (I1 at edit and drop); many test asserts.

## What the player will see
A loop line whose trains can't actually turn back or carry on at its first stop used to keep running, its trains
jumping from the end of the lap to its start. Now it shows as broken with the existing "trains can't turn back at the
end of this line" alert (or the "only goes around one way" alert for lap 1 of a both-ways ring). On an old save the
load lays the crossover it needs, free, as it did before; her Korea save loads with line 93 mended (as on master before
T-6253) or listed among the lines the load stopped. No new strings, no new control, no rule a player reasons about
changes. No changelog item: no player has met it, and the jump was never visible as a bug.

## Edit time and derived state
- **Edit time ok.** `check_line` gains one pass over the line's path (and return): `cycle_gap` builds the joined
  entries and steps through them; `check_run` already walks the same path with more work per step. No whole-world
  scan, no loop over stops or pairs, no cache skipped; a full reload's per-line check gains that one pass per line.
- **Derived state: none new.** `line_broken` stays derived from `check_line`, which now includes the close.

## Production files
- trainworld/sim/src/track/invariants.rs#line_gap#line_breaks#runs_gap
- trainworld/sim/src/track/net/validate.rs#check_route_with#runs_join
- trainworld/sim/src/track/wasm/turns.rs#runs_join
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#mend_one
- trainworld/sim/src/track/wasm/mend_tests.rs#t5668_old_loops_mends_open_lap#t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken
- trainworld/sim/src/track/invariants_tests.rs#valid_lines_break_nothing#i1_quiet_on_crossover_turnbacks#i1_rejects_parallel_track_jump_and_teleport
- trainworld/sim/src/track/world/impact_tests.rs#t5671_open_line_without_partner_return_loaded_with_none_gets_writers_return
- trainworld/docs/track-rules.md (R21 row)

--files "trainworld/sim/src/track/invariants.rs#line_gap#line_breaks#runs_gap,trainworld/sim/src/track/net/validate.rs#check_route_with#runs_join,trainworld/sim/src/track/wasm/turns.rs#runs_join,trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#mend_one,trainworld/sim/src/track/wasm/mend_tests.rs#t5668_old_loops_mends_open_lap#t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken,trainworld/sim/src/track/invariants_tests.rs#valid_lines_break_nothing#i1_quiet_on_crossover_turnbacks#i1_rejects_parallel_track_jump_and_teleport,trainworld/sim/src/track/world/impact_tests.rs#t5671_open_line_without_partner_return_loaded_with_none_gets_writers_return,trainworld/docs/track-rules.md"

## Done command, fixture, budget
- **Fixture:** `crate::track::tests::balloon_fixture()` (tests.rs:2534; dead-end A, stem stop M, loop through K) with
  `old_line(&mut a, 0, &[s, m, k, m, s])` and auto crossovers off, exactly as t5668 builds it: a balloon that runs
  once and can't turn at its first stop, line 93's shape. `old_line`'s sketch already accepts a broken line
  (`old_save`, mend_tests.rs:32-37, lays one).
- **End check:** her Korea save, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save
  C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save
  t6179_day324_loads_in_time -- --ignored --nocapture` (about 5-8 min).
- **Stop rules:**
  - The Korea load ends with no invariant break on drop. If it breaks on another line, stop and report the break.
  - Its broken list against the 83 lines in notes/T-6253.md's probe: the only allowed difference is line 93 (stopped
    instead of running). Any other line that moves, report it with its `check_line` issue; don't fix it here.
  - Any existing test (other than those listed above) that asserted a loop runs while its lap doesn't close: stop and
    ask, with the test and what it expected.
- **Commands:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (this changes which lines run),
  then the Korea load, then `node trainworld/checks/gates.mjs --change fix`.
- **Budget row:** "Trip figures, sim". The orchestrator's NYC figure diff at landing should show no change (NYC
  passes I1 at drop on master, so no NYC loop has an unclosed lap).

## Neon's check (notes/T-6270-check.md), finding by finding
1. **An open line with no return got no gap, so `TrackApi::runs_join` would say true:** right (turns.rs:367,
   oneleg_tests.rs:1012-1015). Folded as Neon proposed: `line_gap` gives that line a gap, and `check_route_with`
   skips the check for `once` on open stops.
2. **`open_lap` matched only NoWayBack, missing an unclosed lap 1 (NoLapBack):** right; the old `!runs_join` form
   caught both laps. Folded as Neon proposed, with the one widening it brings written down under wasm/mend.rs.
   I considered returning NoWayBack for every close gap instead, which keeps `open_lap` to exactly master's set with
   no `runs_join` term. I kept NoLapBack because its alert offers the loop's one-way setting, which is the useful fix
   for a ring whose lap 1 can't close.
3. **`back_run` is already None for a line that runs once, and `old_line` already lays broken lines:** both right.
   The `line_runs_once` guard in `line_breaks` and the `unchecked` fallback are dropped.

## Estimate and builder
- About 60 lines changed. Similar Astra track runs: T-6145 14.8 min, T-6197 27.4 min (notes/agent-tokens.jsonl),
  plus the full suite (about 3 min) and the Korea load (about 8 min): **about 45 min**.
- **Builder: Astra (gpt-6.3-astra)**, as the orchestrator set for this core track-model task.

VERDICT: simplest
edit time ok
derived state: none
visible: a loop whose trains can't turn or carry on at its first stop shows broken (existing alert) instead of running with a jump; old saves mend it on load
